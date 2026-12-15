"""Read the frozen 48 six-equity rollouts and compare seed-matched training diagnostics."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))
from summarize_revision_holdout import REFERENCES, summarize


ARCHIVE = PROJECT / "output/PBIR_six_stock_holdout_48_verified.zip"
ARCHIVE_SHA = "b07782001acd18d78270377737c90f4d4ab4d96114a204b0bc0b765687e494e4"
ROOT = PROJECT / "results/revision_20261204/colab_holdout_complete"
METRICS = ("value_rmse_discounted_return", "raw_advantage_variance")


def checked_runs():
    if sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Six-equity holdout archive differs from its published checksum")
    formal = ROOT / "holdout/formal"
    official = summarize(formal, "Tesla T4")  # Also runs read_arm for every planned arm.
    with ZipFile(ARCHIVE) as z:
        if official != json.loads(z.read("holdout_paired_readout.json")):
            raise ValueError("Recalculated holdout performance differs from the sealed report")
        expected = {name for name in z.namelist() if name.endswith("/completed.json")}
        receipts = sorted(formal.rglob("completed.json"))
        if {r.relative_to(ROOT).as_posix() for r in receipts} != expected or len(expected) != 48:
            raise ValueError("The 48 expected receipt paths are required")
        runs = {}
        calibrations = {}
        for receipt in receipts:
            directory = receipt.parent
            for name in ("completed.json", "result.json", "learning_curve.json", "resolved_config.yaml"):
                file = directory / name
                if file.read_bytes() != z.read(file.relative_to(ROOT).as_posix()):
                    raise ValueError(f"File differs from the sealed archive: {file}")
            result = json.loads((directory / "result.json").read_bytes())
            updates = json.loads((directory / "learning_curve.json").read_bytes())["training_updates"]
            if len(updates) != 50:
                raise ValueError(f"50 training updates required: {directory}")
            for n, update in enumerate(updates, 1):
                if (update["episode"], update["rollout_steps"], update["training_steps"]) != (n, 105, 105*n):
                    raise ValueError(f"Unexpected training grid: {directory}")
                if any(not math.isfinite(update[m]) or update[m] < 0 for m in METRICS):
                    raise ValueError(f"Invalid diagnostic in {directory}")
            group = result["target"], result["source_method"]
            key = (*group, result["ppo_seed"], result["arm"])
            runs[key] = {metric: mean(step[metric] for step in updates) for metric in METRICS}
            cal = result["reward_calibration"]
            if result["arm"] == "matched_direct":
                if (cal["period"] != result["periods"]["train_period"] or cal["status"] != "matched"
                        or cal["n_transitions"] != 105 or cal["ddof"] != 0
                        or not math.isclose(cal["direct_std"] * cal["direct_scale"], cal["pbir_std"])
                        or cal != calibrations.setdefault(group, cal)):
                    raise ValueError(f"Invalid or inconsistent matched-direct calibration: {directory}")
        return runs, calibrations


def summary(values):
    return dict(n=len(values), mean_delta=mean(values), median_delta=median(values),
                lower=sum(x < 0 for x in values), tied=sum(x == 0 for x in values),
                higher=sum(x > 0 for x in values))


def main():
    runs, calibrations = checked_runs()
    pairs = []
    for panel, source, seed, arm in sorted(runs):
        if arm == "pbir":
            for ref in REFERENCES:
                baseline = runs[panel, source, seed, ref]
                deltas = {m: runs[panel, source, seed, arm][m] - baseline[m] for m in METRICS}
                pairs.append(dict(panel=panel, source=source, seed=seed, reference=ref, **deltas))
    def contrasts(selected):
        return {r: {m: summary([p[m] for p in selected if p["reference"] == r]) for m in METRICS}
                for r in REFERENCES}
    groups = []
    for (panel, source), cal in sorted(calibrations.items()):
        subset = [p for p in pairs if (p["panel"], p["source"]) == (panel, source)]
        groups.append(dict(panel=panel, source=source, training_calibration=cal, contrasts=contrasts(subset)))
    report = {
        "input_archive": ARCHIVE.relative_to(PROJECT).as_posix(), "input_sha256": ARCHIVE_SHA,
        "verified_runs": len(runs), "updates_per_run": 50, "environment_steps_per_update": 105,
        "unit": "Mean of 50 episode-level diagnostics per run. Paired differences PBIR minus reference "
                "within panel, frozen-function source and PPO seed. The same training dates recur each episode.",
        "overall": contrasts(pairs), "by_panel_and_source": groups, "pairs": pairs,
        "run_means": [dict(panel=p, source=f, seed=s, arm=a, **v) for (p, f, s, a), v in sorted(runs.items())],
    }
    output = HERE / "holdout_rollout_diagnostics.json"
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if output.exists() and json.loads(output.read_bytes()) != report:
        raise ValueError(f"Previously saved result differs: {output}")
    if not output.exists():
        with output.open("x", encoding="utf-8") as f:
            f.write(content)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
