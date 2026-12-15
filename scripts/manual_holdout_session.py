"""Notebook-side worker for the paired generated-vs-handcrafted PBIR extension."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import platform
from statistics import mean
import sys
from importlib.metadata import PackageNotFoundError, version
import subprocess
from zipfile import ZipFile


LEAVES = ("completed.json", "result.json", "learning_curve.json", "resolved_config.yaml")
SCORES = ("generated", "manual")
OLD_BUNDLE = "0c860c7963150284888e123d5196e49dfaa460c025339cd27dfb4c62391843d1"


def tree(panel, window, source, seed, target, score):
    return Path(target) / panel / window / "seed_42" / source / score / f"ppo_{seed}" / "pbir"


def check_features(project):
    import numpy as np
    from code_sandbox import validate
    from manual_potential import replace_score_with_manual_potential
    rng = np.random.default_rng(20261210)
    for source in ("pbir", "pure_gift"):
        code = (project / "evidence/mechanism_sources/portfolio_5stocks/W1/seed_42" / source / "code.py").read_text(encoding="utf-8")
        original = validate(code)
        manual = validate(replace_score_with_manual_potential(code))
        if not original["ok"] or not manual["ok"]:
            raise ValueError(f"Score interface failed: {source}")
        for direction in (-1, 0, 1):
            raw = rng.uniform(1, 1000, 120)
            log_returns = rng.normal(0, .012, size=19) + direction * .009
            prices = 100 * np.exp(np.cumsum(np.r_[0., log_returns]))
            raw[5:120:6] = prices
            old, new = (np.asarray(c["revise_state"](raw.copy())) for c in (original, manual))
            if not np.array_equal(old, new) or not np.array_equal(new[:120], raw):
                raise ValueError("Generated features or raw prefix changed")
            expected = np.tanh(log_returns[-5:].sum() / (np.sqrt(5) * max(log_returns.std(), .001)))
            if not np.isclose(manual["intrinsic_reward"](new), expected, atol=1e-10):
                raise ValueError("Handcrafted score does not use the adjusted-close slice")


def replay_args(unit, score, output):
    panel, window, source, seed, target = unit
    return ["--dataset", panel, "--window", window, "--source-methods", source,
            "--function-seeds", "42", "--ppo-seeds", str(seed), "--arms", "pbir", "--score-source", score,
            "--target-config", f"configs/revision/{target}.yaml", "--split-adjusted", "--split-events",
            "data/revision/holdout_splits.json", "--require-disjoint-tickers", "--require-unseen-period",
            "--results-dir", str(output)]


def read_pair(root, unit, runtime):
    from analyze_reward_mechanism import read_arm
    panel, window, source, seed, target = unit
    rows, metrics = {}, {}
    for score in SCORES:
        path = root / tree(*unit, score)
        condition, observed_seed, arm, estimates = read_arm(path)
        row = json.loads((path / "result.json").read_bytes())
        if (observed_seed, arm, condition["score_source"], condition["target"], condition["source_method"],
            condition["function_seed"], condition["device"], condition["python_version"], condition["torch_version"],
            condition["ppo"]["max_episodes"], condition["transaction_cost"], condition["turnover_basis"],
            condition["test_scored_days"], condition["checkpoint_training_steps"][-1], condition["dataset"],
            condition["window"], set(condition["validation_scored_days"])) != (
                seed, "pbir", score, target, source, 42, runtime["device"], runtime["python"],
                runtime["packages"]["torch"], 50, .001, "previous_target", 168, 5250, panel, window, {42}):
            raise ValueError(f"Unexpected run settings for {path}")
        if not condition.get("split_ledger_sha256") or (score == "manual" and
                row["manual_potential_id"] != "five_day_momentum_to_risk_v1"):
            raise ValueError(f"Wrong split/score for {path}")
        rows[score] = condition
        metrics[score] = dict(validation_auc=estimates[0], test_sharpe=estimates[1])
    changed = {k for k in rows["generated"].keys() | rows["manual"].keys()
               if rows["generated"].get(k) != rows["manual"].get(k)}
    if changed - {"score_source", "artifact_sha256", "runtime_sha256", "code_sha256", "manual_potential_id"}:
        raise ValueError(f"Unmatched treatment conditions: {sorted(changed)}")
    return metrics


class Session:
    def __init__(self, project, study, identity, restores):
        from revision_checkpoints import merge
        self.project, self.study, self.identity = project, study, identity
        self.plan = json.loads((project / "revision_plan.json").read_bytes())["holdout"]
        previous = json.loads((study / "old-runtime.json").read_bytes())
        missing = []
        for n, v in previous["packages"].items():
            try:
                version(n)
            except PackageNotFoundError:
                missing.append(f"{n}=={v}")
        if missing:
            subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)
        import torch
        device = torch.cuda.get_device_name(0)
        if "T4" not in device:
            raise ValueError(f"This frozen extension requires a T4; actual device: {device}")
        self.runtime = dict(python=platform.python_version(), device=device,
                            packages={n:version(n) for n in previous["packages"]})
        self.root = study / "results"
        merge({"runtime.json":json.dumps(self.runtime, sort_keys=True).encode(),
               ".reward-mechanism-v1":b""}, self.root)
        for payload in restores:
            with ZipFile(io.BytesIO(payload)) as z:
                meta, names = verified_archive(z, self.plan, self.identity)
                if meta["runtime"] != self.runtime:
                    raise ValueError("Recovered checkpoints require their recorded runtime")
                merge({k:z.read(k) for k in names}, self.root)
        print("Frozen source package", OLD_BUNDLE, "runtime", self.runtime, "restored batches", len(restores), flush=True)

    def run(self, index):
        from IPython.display import HTML, display
        from revision_checkpoints import archive, merge
        env = dict(os.environ, GIFT_TORCH_DEVICE="cuda", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
        print(f"Starting pair {index}/{len(self.plan)}", flush=True)
        run = subprocess.run([sys.executable, str(self.study / "manual_holdout_session.py"), str(self.project),
                        str(self.study), str(index)], cwd=self.project, env=env, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError((run.stdout + run.stderr)[-3200:])
        unit = self.plan[index-1]
        members = members_for(unit, index)
        files = {n:(self.root / n).read_bytes() for n in members}
        files["manual_checkpoint.json"] = json.dumps(dict(batch=index, study_sha256=self.identity,
            runtime=self.runtime, files_sha256={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}),
            sort_keys=True).encode()
        data = archive(files)
        with ZipFile(io.BytesIO(data)) as z:
            verified_archive(z, self.plan, self.identity)
        name = f"PBIR_T4_manual_holdout_{index:03}.zip"
        merge({name:data}, self.study / "exports")
        if os.environ.get("PBIR_PRIVATE_OUTPUT_DIR"):
            merge({name:data}, Path(os.environ["PBIR_PRIVATE_OUTPUT_DIR"]))
        print("PBIR_CHECKPOINT_V1 " + json.dumps(dict(name=name, runs=2, chunk=f"manual_{index}",
              sha256=hashlib.sha256(data).hexdigest(), size=len(data))), flush=True)
        display(HTML(f'<a download="{name}" href="data:application/zip;base64,{base64.b64encode(data).decode()}">Download {name}</a>'))

    def report(self):
        rows = [read_pair(self.root, tuple(unit), self.runtime) for unit in self.plan]
        for metric in ("test_sharpe","validation_auc"):
            deltas = [r["generated"][metric]-r["manual"][metric] for r in rows]
            print(f"Generated minus manual {metric}: mean={mean(deltas):+.6f}; positive={sum(x>0 for x in deltas)}/{len(deltas)}")


def members_for(unit, index):
    return {(tree(*unit, score) / leaf).as_posix() for score in SCORES for leaf in LEAVES} | {f"batch_{index:03}.json"}


def verified_archive(z, plan, identity):
    meta = json.loads(z.read("manual_checkpoint.json"))
    i = meta["batch"]
    if type(i) is not int or not 1 <= i <= len(plan) or meta["study_sha256"] != identity:
        raise ValueError("Wrong study identity or batch")
    expected = members_for(plan[i-1], i)
    if set(z.namelist()) != expected | {"manual_checkpoint.json"} or len(z.namelist()) != len(expected)+1:
        raise ValueError("Invalid checkpoint paths")
    if {n:hashlib.sha256(z.read(n)).hexdigest() for n in expected} != meta["files_sha256"]:
        raise ValueError("Checkpoint content hashes differ")
    for score in SCORES:
        path = tree(*plan[i-1], score).as_posix()
        completed = json.loads(z.read(path + "/completed.json"))
        result = json.loads(z.read(path + "/result.json"))
        if (completed["fingerprint"] != result["fingerprint"] or completed["hashes"] != {
                leaf:hashlib.sha256(z.read(path+"/"+leaf)).hexdigest() for leaf in LEAVES if leaf != "completed.json"}):
            raise ValueError(f"Invalid arm receipt: {path}")
    return meta, expected


def worker(project, study, index):
    import run_reward_mechanism as replay
    from revision_checkpoints import merge
    plan = json.loads((project / "revision_plan.json").read_bytes())["holdout"]
    check_features(project)
    if index == "check":
        for unit in plan:
            for score in SCORES:
                replay.main(replay_args(unit, score, study / "results") + ["--dry-run"])
        print("Verified both score interfaces; preflight OK for 12 pairs and 24 planned arms.")
        return
    i = int(index)
    if not 1 <= i <= len(plan):
        raise ValueError("Unknown pair")
    unit = plan[i-1]
    root = study / "results"
    runtime = json.loads((root / "runtime.json").read_bytes())
    baseline = study / "baseline" / tree(*unit, "generated")
    old = json.loads((baseline / "completed.json").read_bytes())
    source_runtime = json.loads((study / "old-runtime.json").read_bytes())
    original = replay.run_arm
    def reuse_or_train(dest, config, row, fingerprint, manifest):
        if (row["score_source"] == "generated" and source_runtime == runtime and old["fingerprint"] == fingerprint
                and not dest.exists()):
            replay.check_completed(baseline, fingerprint)
            merge({leaf:(baseline / leaf).read_bytes() for leaf in LEAVES}, dest)
        original(dest, config, row, fingerprint, manifest)
    replay.run_arm = reuse_or_train
    try:
        for score in SCORES:
            replay.main(replay_args(unit, score, root))
    finally:
        replay.run_arm = original
    metrics = read_pair(root, unit, runtime)
    generated = root / tree(*unit,"generated") / "completed.json"
    origin = ("frozen_holdout" if source_runtime == runtime and generated.read_bytes() ==
              (baseline/"completed.json").read_bytes() else "new_training")
    log = dict(unit=unit, generated_origin=origin, metrics=metrics)
    merge({f"batch_{i:03}.json":json.dumps(log, sort_keys=True).encode()}, root)
    print(json.dumps(log), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("batch", help="1..12 or check")
    args = p.parse_args()
    sys.path[:0] = [str(args.project), str(args.project/"scripts")]
    worker(args.project, args.study, args.batch)
