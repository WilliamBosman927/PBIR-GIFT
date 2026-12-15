"""Recover manual-potential checkpoints and publish paired results only after all 12 arrive."""
import argparse
import ast
import base64
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import mean
import sys
import tempfile
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT), str(PROJECT / "scripts")]
from build_manual_holdout_colab import load_outputs, notebook_assignments, prior_bundle, unpack
from manual_holdout_session import LEAVES, OLD_BUNDLE, read_pair, tree
from metrics import max_drawdown
from revision_checkpoints import merge


METRICS = ("test_sharpe", "validation_auc", "net_return_pct", "max_drawdown_pct")


def immutable_json(destination, name, value):
    merge({name: (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()}, destination)


def run(deployment, snapshot, expected_digest, drive_id, modified):
    payload = snapshot.read_bytes()
    if snapshot.suffix == ".b64":
        payload = base64.b64decode(payload.strip(), validate=True)
    if sha256(payload).hexdigest() != expected_digest:
        raise ValueError("Notebook does not match the Drive SHA-256")
    local = json.loads(deployment.read_bytes())
    cloud = json.loads(payload)
    def code_cells(nb):
        return ["".join(c["source"]).replace("\r\n","\n").rstrip() for c in nb["cells"] if c["cell_type"] == "code"]
    if code_cells(local) != code_cells(cloud):
        raise ValueError("Code cells differ from the deployed notebook")
    bundle = prior_bundle(deployment)
    if sha256(bundle).hexdigest() != OLD_BUNDLE:
        raise ValueError("Original experiment bundle changed")
    plan = json.loads(unpack(bundle)["revision_plan.json"])["holdout"]
    assignments = notebook_assignments(deployment)
    identity = ast.literal_eval(assignments["STUDY_SHA"])
    study = base64.b64decode(ast.literal_eval(assignments["STUDY"]), validate=True)
    if sha256(study).hexdigest() != identity:
        raise ValueError("Manual package checksum mismatch")
    # Each download is merged with archives from previous saves, e.g. on a Colab reconnect.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"cloud.ipynb"
        path.write_bytes(payload)
        old_zips = sorted((HERE / "checkpoints").glob("PBIR_T4_manual_holdout_*.zip"))
        batches, files, runtime = load_outputs([*old_zips, path], plan, identity)
        if not batches:
            print("No complete checkpoint links saved yet.")
            return
        staged = Path(tmp) / "restored"
        merge(files, staged)
        rows = []
        with ZipFile(BytesIO(study)) as frozen:
            for i in sorted(batches):
                unit = plan[i-1]
                panel, window, source, seed, target = unit
                metrics = read_pair(staged, unit, runtime)
                batch = json.loads((staged / f"batch_{i:03}.json").read_bytes())
                if batch["unit"] != unit or batch["generated_origin"] not in ("frozen_holdout", "new_training"):
                    raise ValueError(f"Batch provenance mismatch: {i}")
                for score, values in metrics.items():
                    if any(not math.isclose(v, batch["metrics"][score][metric], abs_tol=1e-9, rel_tol=1e-9)
                           for metric, v in values.items()):
                        raise ValueError(f"Pair metrics differ in batch {i}")
                    relative = tree(*unit, score)
                    if score == "generated" and batch["generated_origin"] == "frozen_holdout":
                        if (runtime != json.loads(frozen.read("old-runtime.json")) or
                                any((staged/relative/leaf).read_bytes() != frozen.read((Path("baseline")/relative/leaf).as_posix())
                                    for leaf in LEAVES)):
                            raise ValueError(f"Reused generated arm differs in batch {i}")
                    result = json.loads((staged/relative/"result.json").read_bytes())
                    daily = result["daily_returns"]
                    values["net_return_pct"] = 100*(math.prod(1+r for r in daily)-1)
                    values["max_drawdown_pct"] = max_drawdown(daily)
                    for k, original in (("net_return_pct","test_total_return"), ("max_drawdown_pct","test_max_drawdown")):
                        if not math.isclose(values[k], result["test_metrics"][original], abs_tol=1e-9, rel_tol=1e-9):
                            raise ValueError(f"Net performance differs: {i} / {score}")
                diff = {k:metrics["generated"][k] - metrics["manual"][k] for k in METRICS}
                rows.append(dict(batch=i, panel=target, source=source, seed=seed,
                                 generated_origin=batch["generated_origin"], arms=metrics, generated_minus_manual=diff))
    merge({f"PBIR_T4_manual_holdout_{i:03}.zip":data for i,data in batches.items()}, HERE / "checkpoints")
    merge(files, HERE / "formal")
    immutable_json(HERE / "formal", "runtime.json", runtime)
    immutable_json(HERE / "provenance", expected_digest+".json",
                   dict(drive_id=drive_id, modified=modified, notebook_sha256=expected_digest,
                        study_sha256=identity, deployed_notebook=deployment.name,
                        merged_checkpoints={i:sha256(z).hexdigest() for i,z in batches.items()}))
    print(f"Verified {len(batches)}/12 pairs; actual archives: {sorted(batches)}")
    if set(batches) != set(range(1,13)):
        return
    groups = []
    for panel, source in sorted({(x["panel"], x["source"]) for x in rows}):
        selected = [x for x in rows if (x["panel"], x["source"]) == (panel, source)]
        if sorted(s["seed"] for s in selected) != [11,29,47]:
            raise ValueError("Incomplete or duplicated PPO seeds")
        groups.append(dict(panel=panel, source=source, mean_delta={
            k:mean(s["generated_minus_manual"][k] for s in selected) for k in METRICS}))
    overall = {}
    for metric in METRICS:
        values = [r["generated_minus_manual"][metric] for r in rows]
        overall[metric] = dict(mean_delta=mean(g["mean_delta"][metric] for g in groups),
                               positive=sum(x>0 for x in values), negative=sum(x<0 for x in values),
                               equal=values.count(0))
    immutable_json(HERE, "formal_paired_readout.json", dict(rows=rows, groups=groups, overall=overall,
                   verified_pairs=len(rows), runtime=runtime, study_sha256=identity,
                   unit="Generated minus five-day risk-normalized momentum, under the same PBIR transformation."))
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("deployment", type=Path)
    p.add_argument("snapshot", type=Path)
    p.add_argument("sha256")
    p.add_argument("drive_id")
    p.add_argument("modified")
    args = p.parse_args()
    run(args.deployment, args.snapshot, args.sha256, args.drive_id, args.modified)
