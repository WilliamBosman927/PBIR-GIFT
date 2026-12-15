"""Portable checkpoint format for the T4 revision notebooks."""

import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ARMS = ("zero", "direct", "matched_direct", "pbir")
LEAVES = ("completed.json", "learning_curve.json", "resolved_config.yaml", "result.json")
META = "revision_checkpoint.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive(contents):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as output:
        for name, payload in sorted(contents.items()):
            info = ZipInfo(name, (2000, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            output.writestr(info, payload)
    return buffer.getvalue()


def arm_dirs(plan, study, index):
    if type(index) is not int or not 1 <= index <= len(plan[study]):
        raise ValueError("Invalid revision batch")
    panel, window, source, seed, condition = plan[study][index - 1]
    target = condition if study == "holdout" else (
        ("config_" if panel == "portfolio_5stocks" else "config2_") + window)
    prefix = f"{study}/formal/{condition}"
    group = f"{prefix}/{target}/{panel}/{window}/seed_42/{source}/generated/ppo_{seed}"
    return prefix + "/.reward-mechanism-v1", [f"{group}/{arm}" for arm in ARMS]


def expected_paths(plan, study, index):
    if index == "report":
        return {f"{study}/formal/{study}_summary.json"}
    marker, folders = arm_dirs(plan, study, index)
    return {marker} | {f"{path}/{leaf}" for path in folders for leaf in LEAVES}


def export_name(study, index):
    label = "report" if index == "report" else f"{index:03}"
    return f"PBIR_T4_revision_{study}_{label}.zip"


def verify(payload, plan, bundle_sha):
    with ZipFile(io.BytesIO(payload)) as z:
        meta = json.loads(z.read(META))
        study, index = meta["study"], meta["batch"]
        if meta["schema"] != 1 or meta["bundle_sha256"] != bundle_sha or study not in plan:
            raise ValueError("Checkpoint does not belong to this revision package")
        names = expected_paths(plan, study, index)
        if set(z.namelist()) != names | {META} or len(z.namelist()) != len(names) + 1:
            raise ValueError("Unexpected, duplicate or missing revision ZIP entries")
        files = {name: z.read(name) for name in names}
    if set(meta["runtime"]) != {"device", "python", "packages"}:
        raise ValueError("Missing runtime identity")
    if index == "report":
        report = json.loads(next(iter(files.values())))
        if report["study"] != study or report["verified_runs"] != len(plan[study]) * len(ARMS):
            raise ValueError("Incomplete revision report")
    else:
        marker, folders = arm_dirs(plan, study, index)
        if files[marker] != b"":
            raise ValueError("Invalid experiment root marker")
        panel, window, source, seed, condition = plan[study][index - 1]
        for folder in folders:
            arm = folder.split("/")[-1]
            row = json.loads(files[f"{folder}/result.json"])
            receipt = json.loads(files[f"{folder}/completed.json"])
            hashes = {leaf: digest(files[f"{folder}/{leaf}"]) for leaf in LEAVES[1:]}
            if hashes != receipt["hashes"] or receipt["fingerprint"] != row["fingerprint"]:
                raise ValueError(f"Invalid run receipt in {folder}")
            want = (panel, window, source, seed, arm, 42, "generated", folder.split("/")[3], 50)
            got = (row["dataset"], row["window"], row["source_method"], row["ppo_seed"], row["arm"],
                   row["function_seed"], row["score_source"], row["target"], row["ppo"]["max_episodes"])
            if (got != want or not re.fullmatch(r"[0-9a-f]{64}", row["fingerprint"])
                    or ("observation_splits" in row) != (condition != "raw")
                    or row["device"] != meta["runtime"]["device"]
                    or row["python_version"] != meta["runtime"]["python"]
                    or row["torch_version"] != meta["runtime"]["packages"]["torch"]):
                raise ValueError(f"Run metadata does not match the formal batch in {folder}")
    return meta, files


def pack(root, plan, meta):
    files = {n: (root / n).read_bytes() for n in expected_paths(plan, meta["study"], meta["batch"])}
    files[META] = json.dumps(meta, sort_keys=True).encode()
    data = archive(files)
    verify(data, plan, meta["bundle_sha256"])
    return data


def merge(files, dest):
    for name, data in files.items():
        path = dest / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Conflicting existing results at {path}")
    for name, data in files.items():
        path = dest / name
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".partial")
            tmp.write_bytes(data)
            tmp.replace(path)
