"""Verify private D2 batches and build a read-only analysis input tree without retraining."""
import argparse
import json
from pathlib import Path
import sys

from audit_d2_colab import audit
from build_d2_colab import checkpoint, labels, parse_label, sha, stash

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.d2_study import PLAN
from scripts.d2_intervals import SCOPES, scope_plan


def expected_units(plan, scope):
    study = scope_plan(plan, scope)
    return {label for window in study["windows"] for seed in study["function_seeds"]
            for label in labels(window, seed)}


def assemble(index, dest, scope):
    """Use only complete archives and retain their deployment and receipt hashes."""
    entries = json.loads(index.read_bytes())
    plan = json.loads(PLAN.read_bytes())
    expected = expected_units(plan, scope)
    collected, members, fingerprints = {}, {}, set()
    for entry in entries:
        window, seed = entry["window"], entry["function_seed"]
        folder, notebook = (index.parent / entry[k] for k in ("folder","notebook"))
        result = audit(folder, notebook, window, seed)
        if result["partial"] or not result["completed"]:
            raise ValueError(f"Missing or partly completed batch: {folder}")
        for file in sorted((folder / "runs/receipts").glob("*.zip")):
            data = file.read_bytes()
            meta, files = checkpoint(data, result["package_sha256"])
            if not meta["complete"]:
                continue
            name = meta["label"]
            if name not in expected or name in collected:
                raise ValueError(f"Unexpected or duplicate completion: {name}")
            if parse_label(name)[:2] != (window, seed):
                raise ValueError("Window or seed differs from batch descriptor")
            if meta["runtime"]["gpu"] not in ("Tesla T4", "NVIDIA T4"):
                raise ValueError("Non-T4 receipt")
            fingerprints.add(json.dumps(meta["runtime"], sort_keys=True))
            collected[name] = dict(bundle_sha256=meta["bundle_sha256"],receipt_sha256=sha(data),
                notebook_sha256=result["frozen_notebook_sha256"], study_fingerprint=result["study_fingerprint"])
            for key, blob in files.items():
                if key in members and members[key] != blob:
                    raise ValueError(f"Conflicting shared files: {key}")
                members[key] = blob
    if set(collected)!=expected:
        raise ValueError(f"Missing {len(expected-set(collected))} complete units for {scope}")
    if len(fingerprints)!=1:
        raise ValueError("Inconsistent runtime metadata. Keep the affected deployments separate.")
    provenance = {"scope":scope, "runtime":json.loads(fingerprints.pop()), "completed":collected,
                  "member_sha256":{k:sha(v) for k,v in members.items()}}
    wanted = (json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    manifest = dest/"assembly.json"
    if dest.exists() and any(dest.iterdir()) and (not manifest.is_file() or manifest.read_bytes()!=wanted):
        raise ValueError("Use a new analysis folder, separate from source archives")
    for key, blob in members.items():
        stash(dest/key, blob)
    stash(manifest, wanted)
    return len(collected), len(members)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--scope", choices=SCOPES, default="launch")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    print("Verified units and members", assemble(a.index, a.output, a.scope))
