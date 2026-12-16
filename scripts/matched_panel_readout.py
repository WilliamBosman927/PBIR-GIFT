"""Joint D1/D2 report on verified, independently generated, date-aligned windows.

Example (full run by default):
    python scripts/matched_panel_readout.py --d2 D2_W1 ... D2_W6 --d1 D1_W1 ... D1_W6 \
        --d1-template private/PBIR_D1_W1W2_Parallel_T4.ipynb --output results/matched

Each directory contains assembly.json and the audited paths for one window.
Use --interim explicitly for a chronological prefix. Never execute a generated
function, notebooks, or code found in results directories.
"""
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
from build_d2_colab import members, project_bundle, sha, stash
from build_revision_colab import prior_bundle
from d2_progress import (KEYS, TITLES, block_estimates, check_sequence, effect_means,
                         validate_calendar)
from d2_window_queue import PILOT_RUNTIME
from prepare_d1_counterpart import ADDITIONAL, D2_PACKAGE
from prepare_d1_parallel import D1_PACKAGE, DEFAULT
from scripts.d2_intervals import CONTRASTS, sr
from scripts.d2_study import PLAN

D2_FIRST = "d4987fbed19cedaa31df2983b41ab11d95175aea1294ac2dd37801eb40e4d23c"
STUDIES = {"D2": D2_PACKAGE, "D1": D1_PACKAGE}
PROTOCOL = ("panels", "selected_ppo", "ppo_fixed", "portfolio", "pbir", "llm",
            "generation", "windows", "function_seeds", "ppo_seeds", "sources", "arms", "analysis")


def gate(root, panel, window):
    raw = (root/"assembly.json").read_bytes()
    a = json.loads(raw)
    if (a["scope"] != window.lower() or a["runtime"] != PILOT_RUNTIME
            or len(a["completed"]) != 28):
        raise ValueError("Different window, runtime or incomplete receipt index")
    if (panel, window) == ("D2", "W1"):
        # Only the accepted D2 W1 pilot plus its verified continuations
        # can use the original three notebook packages.
        if sha(raw) != D2_FIRST:
            raise ValueError("Unrecognized D2 W1 archival index")
    elif {r["bundle_sha256"] for r in a["completed"].values()} != {STUDIES[panel]}:
        raise ValueError("Incorrect panel or legacy package")
    return sha(raw)


def isolated_audit():
    """Executed in a temporary copy of one SHA-pinned engine and trusted audit code."""
    import json
    from hashlib import sha256
    from pathlib import Path
    import numpy as np
    from scripts.d2_study import PLAN, prepared
    from scripts.d2_evaluate import accepted
    from scripts.d2_window_stats import benchmarks, verified_panel
    from scripts.d2_intervals import load

    manifest = json.loads(Path("inputs.json").read_bytes())
    cfg = json.loads(PLAN.read_bytes())
    rows, arrays = [], {}
    for name, path in manifest.items():
        spec = prepared(name)
        if path is None:
            rows.append({k:spec[k] for k in ("window","source_period","splits","scored_dates","tickers","model")})
            continue
        root = Path(path)
        info, cube, original, ids, spec = verified_panel(root, name)
        if len(benchmarks(root, spec, info["runtime"])) != 8:
            raise ValueError("Incomplete independent baselines")
        _, hashes = load(root, name.lower())
        if hashes != original["verified_result_sha256"]:
            raise ValueError("Changed policy paths")
        eq = accepted(root/name/"baselines/equal_weight")
        if eq["scored_dates"] != info["scored_dates"] or eq["arm"] != "equal_weight":
            raise ValueError("Misaligned equal-weight path")
        arrays[name] = cube
        arrays[name+"_equal"] = np.asarray(eq["daily_returns"], float)
        rows.append(dict(window=name, source_period=info["source_period"], splits=info["periods"],
                         scored_dates=info["scored_dates"], tickers=info["tickers"], model=info["model"],
                         point=original["point"], candidates=sum(s["trained"] for s in info["sources"]),
                         ids=sorted(sha256(i.encode()).hexdigest() for i in ids)))
    np.savez("paths.npz", **arrays)
    Path("proof.json").write_text(json.dumps({"rows":rows, "plan":cfg}, allow_nan=False), encoding="utf-8")


def read_panel(panel, roots, windows, template=None):
    if len(roots) != len(windows) or not windows or len(set(windows)) != len(windows):
        raise ValueError("Require one directory for each distinct window")
    hashes = [gate(r,panel,w) if r is not None else None for r,w in zip(roots,windows)]
    bundle = project_bundle() if panel == "D2" else prior_bundle(template)
    if sha(bundle) != STUDIES[panel]:
        raise ValueError("Unverified engine")
    code = members(bundle)
    for name in (*ADDITIONAL, "scripts/d2_window_stats.py"):
        if name in code:
            raise ValueError("Audit would overwrite a pinned module")
        code[name] = (ROOT/name).read_bytes()
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        for name, raw in code.items():
            stash(base/name, raw)
        manifest = {w:str(r.resolve()) if r is not None else None for w,r in zip(windows,roots)}
        (base/"inputs.json").write_text(json.dumps(manifest), encoding="utf-8")
        script = ("import sys,os\nsys.path[:0]=[os.getcwd(),os.path.join(os.getcwd(),'scripts')]\n"
                  + inspect.getsource(isolated_audit) + "\nisolated_audit()")
        subprocess.run([sys.executable, "-I", "-B", "-c", script], cwd=base, check=True)
        proof = json.loads((base/"proof.json").read_bytes())
        with np.load(base/"paths.npz", allow_pickle=False) as data:
            paths = {k:data[k] for k in data.files}
    ref = json.loads(PLAN.read_bytes())
    if any(ref[key] != proof["plan"][key] for key in PROTOCOL):
        raise ValueError("Unmatched study configuration")
    for row, w, r, h in zip(proof["rows"], windows, roots, hashes, strict=True):
        if (row["window"] != w or row["model"] != ref["llm"]["model"]
                or row["tickers"] != ref["panels"][panel]):
            raise ValueError("Unexpected panel, window or model")
        if r is not None:
            if gate(r,panel,w) != h:
                raise ValueError("Assembly changed during audit")
            row["assembly_sha256"] = h
            point = effect_means(sr(paths[w]))
            np.testing.assert_allclose(point[:len(CONTRASTS)],
                                       [row["point"][k] for k in CONTRASTS], rtol=0, atol=1e-10)
    return proof["rows"], paths


def paired_inputs(d2, d1, windows, plan):
    if set(plan["panels"]["D1"]) & set(plan["panels"]["D2"]):
        raise ValueError("Overlapping stocks")
    seen, entries, evidence = set(), [], []
    for i, w in enumerate(windows):
        a, b = d2[0][i], d1[0][i]
        if a["window"] != w or any(a[k] != b[k] for k in
                ("window","source_period","splits","scored_dates","model")):
            raise ValueError("Source, training, validation or scoring periods differ")
        groups, exposure = [], []
        row = dict(window=w, first=a["scored_dates"][0], last=a["scored_dates"][-1],
                   days=len(a["scored_dates"]))
        for panel, item, paths in (("D2",a,d2[1]), ("D1",b,d1[1])):
            if (item["tickers"] != plan["panels"][panel] or item["model"] != plan["llm"]["model"]
                    or not item.get("assembly_sha256")):
                raise ValueError("Unexpected universe, model or missing receipt")
            ids = set(item["ids"])
            if len(ids) != 120 or len(item["ids"]) != 120 or seen.intersection(ids):
                raise ValueError("Missing or reused provider response")
            seen.update(ids)
            row[panel] = dict(assembly_sha256=item["assembly_sha256"], trained_candidates=item["candidates"])
            groups.append((item["scored_dates"], paths[w]))
            x = paths[w+"_equal"]
            if x.shape != (row["days"],) or not np.isfinite(x).all() or np.std(x)==0:
                raise ValueError("Invalid equal-weight series")
            exposure.append(x)
        row["equal_return_correlation"] = float(np.corrcoef(*exposure)[0,1])
        entries.append(groups)
        evidence.append(row)
    common = validate_calendar(entries)
    if windows == plan["windows"] and common != 629:
        raise ValueError("Incorrect full calendar")
    return entries, evidence, common


def gather(d2, d1, template, interim=False):
    plan = json.loads(PLAN.read_bytes())
    if len(d2) != len(d1) or not d2 or len(d2) > len(plan["windows"]):
        raise ValueError("Unbalanced panel coverage")
    if len({p.resolve() for p in [*d2,*d1]}) != len(d2)*2:
        raise ValueError("A results directory cannot be reused")
    windows = plan["windows"][:len(d2)]
    check_sequence(windows,plan,not interim)
    for panel, roots in (("D2",d2),("D1",d1)):
        for w,r in zip(windows,roots):
            gate(r,panel,w)
    a, b = read_panel("D2",d2,windows), read_panel("D1",d1,windows,template)
    entries, evidence, common = paired_inputs(a,b,windows,plan)
    cfg, effects = plan["analysis"], {}
    for length in (cfg["bootstrap_block"], *cfg["sensitivity"]):
        block = block_estimates(entries,length,cfg["replicates"],cfg["bootstrap_seed"])
        effects[str(length)] = block["estimates"]
    eq = [np.concatenate([panel[1][w+"_equal"] for w in windows]) for panel in (a,b)]
    return dict(stage="complete" if windows==plan["windows"] else "interim",
                windows=windows, pending=plan["windows"][len(windows):], common_dates=common,
                paths=144*len(windows), unique_responses=240*len(windows), panels=plan["panels"],
                runtime=PILOT_RUNTIME, model=plan["llm"]["model"], engines=STUDIES, protocol=cfg,
                inputs=evidence, equal_return_correlation=float(np.corrcoef(*eq)[0,1]), effects=effects)


def brief(report):
    cfg = report["protocol"]
    n = len(report["windows"])
    headline = "六窗验收" if report["stage"]=="complete" else "中期核查"
    rows = [f"# D1 与 D2 同期对照 · {headline}", "",
            f"共 {n} 个窗口，{report['paths']} 条四臂策略，共用 {report['common_dates']} 个计分日。"
            f"两组等权基线净日收益相关系数为 {report['equal_return_correlation']:.3f}。",
            "每组独立生成并筛选函数。各策略先计算窗内净测试 Sharpe，再对配对差和各窗口依次等权平均。"]
    if report["pending"]:
        rows.append("尚缺 " + "、".join(report["pending"]) + "。本次核查不用于选择是否停止或调整参数。")
    rows += ["", "| 对照 | D1 | D2 | D2 减 D1 |", "|---|---:|---:|---:|"]
    main = report["effects"][str(cfg["bootstrap_block"])]
    for key, title in zip(KEYS,TITLES):
        cells = []
        for panel in ("D1","D2","D2_minus_D1"):
            x = main[panel][key]
            cells.append(f"{x['mean']:+.3f} [{x['interval'][0]:+.3f}, {x['interval'][1]:+.3f}]")
        rows.append("| " + " | ".join([title, *cells]) + " |")
    rows += ["", "| 窗口 | 计分天数 | 等权日收益相关系数 | D1 完整流程差 | D2 完整流程差 |",
             "|---|---:|---:|---:|---:|"]
    for i, row in enumerate(report["inputs"]):
        point = [main[p]["end_to_end"]["by_window"][i] for p in ("D1","D2")]
        rows.append(f"| {row['window']} | {row['days']} | {row['equal_return_correlation']:.3f} | "
                    f"{point[0]:+.3f} | {point[1]:+.3f} |")
    rows += ["", f"方括号为 {cfg['replicates']:,} 次、{cfg['bootstrap_block']} 日循环区块重抽的逐项 95% 区间。"
             "同一窗口的两组股票和所有训练路径沿用同一批日期索引。各窗口单独抽样。"
             "D2 减 D1 衡量同一方法差值在两组之间的变化。区间含零仍不足以证明两组效果等价。",
             "这些区间固定了已训练策略与历史时期，未校正多次查看或多个对照。"
             "D1 参与过前期开发，两组同日交易，不能把两组计为两倍的时间样本。"
             "[查看逐窗配对、5 日和 20 日敏感性及逐窗剔除结果](matched.json)"]
    return "\n".join(rows)+"\n"


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--d2", type=Path, nargs="+", required=True)
    cli.add_argument("--d1", type=Path, nargs="+", required=True)
    cli.add_argument("--d1-template", type=Path, default=DEFAULT/"private/PBIR_D1_W1W2_Parallel_T4.ipynb")
    cli.add_argument("--interim", action="store_true")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = gather(args.d2,args.d1,args.d1_template,args.interim)
    dest = args.output/("through_"+result["windows"][-1].lower())
    stash(dest/"matched.json",(json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    stash(dest/"matched.md",brief(result).encode())
    print(result["stage"],result["paths"],"paths,",result["common_dates"],"common dates",dest)
