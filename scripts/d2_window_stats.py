"""Independent within-window checks for the frozen four-arm study. No provider or PPO."""
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from build_d2_colab import ARMS, FUNCTION_SEEDS, SEEDS, SETS, traditional_files
from assemble_d2_batches import expected_units
from scripts.d2_study import PLAN, prepared, digest
from scripts.d2_evaluate import ENGINE, accepted, configuration, score_test, selected, train
from scripts.d2_generate import get, encoded, sha
from scripts.d2_intervals import sr, CONTRASTS
from scripts.d2_diagnostics import analyze, receipt_path
from metrics import max_drawdown


def check_source(root, spec, source, fseed, runtime):
    """Reconstruct candidate panel, identity and ordering, without executing any LLM output."""
    window = spec["window"]
    path = selected(root, spec, source, fseed)
    manifest = json.loads(path.read_bytes())
    folder = path.parent.parent
    ctx = manifest["source"]["generation_fingerprint"]
    cell = get(folder / "cell.json", ctx)
    software = cell["runtime"]
    if (cell["identity"]["study"] != spec["fingerprint"]
            or sha(encoded(cell["identity"])) != ctx
            or cell["clipped_input"] != manifest["source"]["source_input"]
            or cell["clipped_input"]["first"] < spec["source_period"][0]
            or cell["clipped_input"]["last"] > spec["source_period"][1]
            or software["device"] != runtime["gpu"] or software["python"] != runtime["python"]
            or any(software[k] != runtime["packages"][k] for k in ["torch", "numpy"])):
        raise ValueError("Wrong source calendar or software")
    proof = get(folder / "selection.json", ctx)
    names = {"cell.json"} | {p.relative_to(folder).as_posix() for p in folder.glob("round_*/*.json")
                             if "failure_" not in p.name}
    if names != set(proof["evidence_sha256"]):
        raise ValueError("Unaccounted generation evidence")
    trials, ids = [], []
    invalid = bad_rules = excluded = tokens = 0
    for i in range(1, 6):
        stage = folder / f"round_{i:02d}"
        for j in (1, 2, 3, 9):
            p = stage / f"response_{j}.json"
            # Resolve an integrity digest, then use only metadata from the payload.
            req = json.loads(p.read_bytes())["data"]["request"]
            reply = get(p, sha(encoded([ctx, req])))["response"]
            if (req["model"] != spec["model"] or reply["model"] != spec["model"]
                    or req["temperature"] != spec["cfg"]["llm"]["temperature"]
                    or req["seed"] != fseed + 10 * (i - 1) + j or not reply["id"]):
                raise ValueError("Unexpected generation receipt")
            ids.append(reply["id"])
            tokens += int(reply["total_tokens"] or 0)
        invalid_rules = (stage / "invalid_rules.json").is_file()
        bad_rules += int(invalid_rules)
        used = 0
        for j in (1, 2, 3):
            rejected = (stage / f"invalid_{j}.json").is_file()
            invalid += int(rejected)
            p = stage / f"train_{j}.json"
            if p.is_file() == (rejected or invalid_rules):
                raise ValueError("Candidate without a unique disposition")
            if not p.is_file():
                excluded += int(not rejected and invalid_rules)
                continue
            used += 1
            outcome = get(p, json.loads(p.read_bytes())["context"])
            score = outcome["performance"]["sharpe"]
            if not np.isfinite(score):
                raise ValueError("Nonfinite training score")
            trials.append(dict(round=i, slot=j, train_sharpe=score))
        if bool(used) != (stage / "feedback.json").is_file():
            raise ValueError("Round feedback does not describe a completed selection")
    if (trials != proof["ranked"] or len(trials) + invalid + excluded != 15
            or len(set(ids)) != 20 or len(list(folder.glob("round_*/response_*.json"))) != 20):
        raise ValueError("Source trial panel or model response discrepancy")
    chosen = max(trials, key=lambda item: item["train_sharpe"])
    if (chosen["round"], chosen["slot"]) != (proof["best_round"], proof["best_slot"]):
        raise ValueError("Selection mismatch")
    rules = json.loads((path.parent / "reward_config.json").read_bytes())
    return dict(source=source, function_seed=fseed, responses=len(ids), tokens=tokens,
                trained=len(trials), invalid_code=invalid, invalid_rule_rounds=bad_rules,
                skipped_rules=excluded, failure_records=len(list(folder.glob("round_*/*failure_*.json"))),
                artifact=sha(path.read_bytes()), risk_lambda=rules["lambda"],
                risk_rules=[e["rule"] for e in rules["reward_rules"]], **chosen), ids


def benchmarks(root, spec, runtime):
    rows = []
    identities = {n: sha256((ROOT/n).read_bytes()).hexdigest() for n in (
        "traditional_baselines.py", "config_traditional_baselines.yaml",
        "portfolio_env.py", "metrics.py", "scripts/d2_traditional.py")}
    for key in traditional_files(spec["window"]):
        f = Path(key)
        data = json.loads((root / f).read_bytes())
        rec = data["record"]
        method, seed = rec["method"], rec["seed"]
        expected = f"seed_{seed}" if method == "xgboost" else "deterministic"
        pkg = runtime["packages"]
        stamp = digest([spec["fingerprint"], identities, method, seed, pkg["numpy"],
                        pkg["pandas"], pkg["xgboost"] if seed is not None else None])
        if (f.parent.name != method or f.stem != expected or rec["window"] != spec["window"]
                or rec["scored_dates"] != spec["scored_dates"] or rec["tickers"] != spec["tickers"]
                or not rec["lookahead_safe"] or digest(rec) != data["record_hash"]
                or stamp != data["fingerprint"]):
            raise ValueError("Traditional baseline provenance mismatch")
        if method == "xgboost" and (rec["xgboost_training_period"] != [
                spec["source_period"][0], spec["splits"]["train_period"][1]]
                or not rec["xgboost_training_samples"] > 0):
            raise ValueError("XGBoost training period differs")
        ret = np.asarray(rec["daily_returns"], float)
        metrics = rec["test_result"]
        if ret.shape != (len(spec["scored_dates"]),) or not np.isfinite(ret).all():
            raise ValueError("Invalid baseline daily returns")
        np.testing.assert_allclose([sr(ret), 100 * (np.prod(1+ret) - 1), max_drawdown(ret)],
                                   [metrics["test_sharpe"], metrics["test_total_return"],
                                    metrics["test_max_drawdown"]], atol=2e-8, rtol=1e-8)
        rows.append(dict(method=method, seed=seed, sharpe=metrics["test_sharpe"],
                         total_return_pct=metrics["test_total_return"],
                         max_drawdown_pct=metrics["test_max_drawdown"],
                         mean_daily_turnover=metrics["test_average_turnover"]))
    return rows


def contrasts(x):
    """Input ends in generation seed, PPO seed, source, arm. Keep every paired effect."""
    if ARMS != ("zero", "direct", "matched_direct", "pbir") or SETS != ("pure_gift", "pbir"):
        raise ValueError("Unexpected ordering of reward modes or sources")
    if x.shape[-4:] != (3, 3, 2, 4) or not np.isfinite(x).all():
        raise ValueError("Need a balanced, complete 3 by 3 by 2 by 4 design")
    zero, direct, matched, pbir = np.moveaxis(x, -1, 0)
    mode = pbir - direct
    out = dict(end_to_end=pbir[..., 1] - direct[..., 0],
               pbir_minus_zero=pbir - zero, pbir_minus_matched_direct=pbir - matched,
               pbir_minus_direct=mode, matched_minus_direct=matched - direct,
               direct_minus_zero=direct - zero, matched_minus_zero=matched - zero,
               source_effect=((pbir[..., 1] - pbir[..., 0]) + (direct[..., 1] - direct[..., 0])) / 2,
               source_interaction=mode[..., 1] - mode[..., 0])
    for i, name in enumerate(SETS):
        for k in ("pbir_minus_zero", "pbir_minus_matched_direct", "pbir_minus_direct"):
            out[f"{name}_{k}"] = out[k][..., i]
    if (not np.allclose(out["end_to_end"], out["source_effect"] + mode.mean(axis=-1), atol=1e-12, rtol=0)
            or not np.allclose(mode, out["matched_minus_direct"] + out["pbir_minus_matched_direct"],
                               atol=1e-12, rtol=0)):
        raise ValueError("Broken decomposition")
    return out


def holm(p):
    a = np.asarray(p, float)
    if a.ndim != 1 or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("Invalid p-values")
    order = np.argsort(a)
    out = np.empty_like(a)
    out[order] = np.minimum(1, np.maximum.accumulate(a[order] * np.arange(len(a), 0, -1)))
    return out


def samples(cube, length, reps, seed):
    """Use identical date blocks across the full fitted panel. Never sample PPO rows."""
    if cube.ndim != 5 or cube.shape[:4] != (3, 3, 2, 4) or not np.isfinite(cube).all():
        raise ValueError("Invalid four-arm daily panel")
    n = cube.shape[-1]
    if not 0 < length <= n or reps < 2:
        raise ValueError("Invalid resampling configuration")
    point = contrasts(sr(cube))
    rng = np.random.default_rng(seed)
    draws = {k: np.empty(reps) for k in point}
    for i in range(0, reps, 12):
        count = min(12, reps-i)
        start = rng.integers(n, size=(count, (n+length-1)//length))
        idx = ((start[..., None] + np.arange(length)) % n).reshape(count, -1)[:, :n]
        boot = contrasts(np.moveaxis(sr(cube[..., idx]), -1, 0))
        for k, values in boot.items():
            draws[k][i:i+count] = values.reshape(count, -1).mean(axis=1)
    return point, draws


def statistics(cube, cfg, original):
    """Compare independent calculations to the protocol implementation, including 5/20-day intervals."""
    results = {}
    for length in (cfg["bootstrap_block"], *cfg["sensitivity"]):
        raw, draws = samples(cube, length, cfg["replicates"], cfg["bootstrap_seed"])
        for key in raw:
            z = raw[key].ravel()
            effect = float(z.mean())
            ci = np.quantile(draws[key], [.025, .975]).tolist()
            r = results.setdefault(key, dict(mean=effect, sd=float(z.std(ddof=1)),
                                  median=float(np.median(z)), positive=int((z>0).sum()),
                                  n=len(z), interval={}, by_generation=raw[key].reshape(3, -1).mean(axis=1).tolist(),
                                  by_ppo=np.moveaxis(raw[key], 1, 0).reshape(3, -1).mean(axis=1).tolist(),
                                  values=raw[key].tolist()))
            r["interval"][str(length)] = ci
            if key in CONTRASTS:
                expected = [original["point"][key], *original["intervals"][str(length)][key]]
                np.testing.assert_allclose([effect, *ci], expected, atol=1e-10, rtol=0)
                if length == cfg["bootstrap_block"]:
                    # Exploratory, centered two-sided tail, conditional on fixed trajectories.
                    r["p"] = float((1 + (abs(draws[key]-effect) >= abs(effect)).sum()) / (1+len(draws[key])))
    for k, corrected in zip(CONTRASTS, holm([results[k]["p"] for k in CONTRASTS])):
        results[k]["holm"] = float(corrected)
    return results


def require_interval_inputs(assembly, original, window, cfg):
    """Check the exact 72 paths, not just the number of checksummed files."""
    paths = {f"{window}/paired/{source}/seed_{f}/ppo_{s}/{arm}/result.json"
             for f in FUNCTION_SEEDS for s in SEEDS for source in SETS for arm in ARMS}
    observed = original["verified_result_sha256"]
    if (original["scope"] != window.lower() or set(observed) != paths
            or any(assembly["member_sha256"].get(n) != h for n, h in observed.items())):
        raise ValueError("Intervals do not refer to the expected 72 paths")
    if (original["seed"] != cfg["bootstrap_seed"] or original["replicates"] != cfg["replicates"]
            or original["primary_block"] != cfg["bootstrap_block"]
            or set(original["intervals"]) != {str(n) for n in (cfg["bootstrap_block"], *cfg["sensitivity"])}
            or set(original["point"]) != set(CONTRASTS)
            or any(set(row) != set(CONTRASTS) for row in original["intervals"].values())):
        raise ValueError("Unexpected interval settings")


def engine_hashes():
    """Use the training engine and scoring functions, independent of the notebook driver."""
    return (digest({n: sha((ROOT / n).read_bytes()) for n in ENGINE}),
            digest([inspect.getsource(fn) for fn in (configuration, score_test, train)]))


def check_runtime(row, runtime, hashes):
    device = "cpu" if row["arm"] == "equal_weight" else runtime["gpu"]
    if (runtime["gpu"] not in ("Tesla T4", "NVIDIA T4") or row["device"] != device
            or row["python_version"] != runtime["python"]
            or any(row[k+"_version"] != runtime["packages"][k] for k in ("numpy", "torch"))
            or (row["runtime_sha256"], row["evaluator_sha256"]) != hashes):
        raise ValueError("Policy runtime or engine differs from the verified study")


def verified_panel(root, window):
    """Rebuild each daily return series and its provenance before any resampling."""
    tag = window.lower()
    plan = json.loads(PLAN.read_bytes())
    spec = prepared(window)
    if tag not in {w.lower() for w in plan["windows"]}:
        raise ValueError("Unknown window")
    assembly = json.loads((root / "assembly.json").read_bytes())
    if assembly["scope"] != tag or set(assembly["completed"]) != expected_units(plan, tag):
        raise ValueError("A complete verified window is required")
    if {v["study_fingerprint"] for v in assembly["completed"].values()} != {spec["fingerprint"]}:
        raise ValueError("Another study's receipts in this assembly")
    for name, expected in assembly["member_sha256"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root.resolve()) or sha(p.read_bytes()) != expected:
            raise ValueError("Changed assembly member")
    runtime = assembly["runtime"]
    report = root / "reports" / tag
    original = json.loads((report / "paired_date_block_intervals.json").read_bytes())
    require_interval_inputs(assembly, original, window, plan["analysis"])
    # Rebuild audit tables from the verified inputs. No cached summary can change a result.
    analyze(root, root, tag)
    srcs, all_ids, scales = [], [], {}
    for f in FUNCTION_SEEDS:
        for source in SETS:
            row, ids = check_source(root, spec, source, f, runtime)
            srcs.append(row)
            all_ids.extend(ids)
    if len(set(all_ids)) != 120:
        raise ValueError("Duplicate model response identifiers")
    ledger = pd.read_csv(report / "units.csv", keep_default_na=False, dtype=str)
    if len(ledger) != 76 or not ledger.fingerprint.is_unique:
        raise ValueError("Unexpected test policy count or duplicate fingerprint")
    hashes = engine_hashes()
    returns = {}
    for u in ledger.to_dict("records"):
        folder = receipt_path(u, root, root)
        r = accepted(folder, u["fingerprint"])
        check_runtime(r, runtime, hashes)
        if r["arm"] not in ARMS:
            continue
        k = (r["function_seed"], r["ppo_seed"], r["source_method"], r["arm"])
        if k in returns or r["scored_dates"] != spec["scored_dates"]:
            raise ValueError("Duplicate or misaligned return path")
        returns[k] = r["daily_returns"]
        if r["arm"] == "matched_direct":
            cal = r["reward_calibration"]
            if scales.setdefault((k[0], k[2]), cal) != cal:
                raise ValueError("Scale differs across PPO seeds")
    if len(returns) != 72:
        raise ValueError("Incomplete panel")
    for r in srcs:
        r["calibration"] = scales[r["function_seed"], r["source"]]
    cube = np.asarray([[[[returns[f, s, src, arm] for arm in ARMS] for src in SETS]
                       for s in SEEDS] for f in FUNCTION_SEEDS])
    info = dict(window=window, source_period=spec["source_period"], periods=spec["splits"],
                tickers=spec["tickers"], scored_dates=spec["scored_dates"], model=spec["model"],
                protocol=plan["analysis"], runtime=runtime, sources=srcs)
    return info, cube, original, set(all_ids), spec


def intake(root, window):
    info, cube, original, _, spec = verified_panel(root, window)
    return dict(**info, stats=statistics(cube, info["protocol"], original),
                baselines=benchmarks(root, spec, info["runtime"]),
                assembly_sha256=sha((root / "assembly.json").read_bytes()))
