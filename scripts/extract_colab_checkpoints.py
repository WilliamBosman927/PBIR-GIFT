"""Verify exported Colab checkpoint links and restore their run tree and optional full summary."""

import argparse
import base64
import binascii
import hashlib
import io
import json
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
import re
import tempfile
from zipfile import BadZipFile, ZipFile


MARKER = "PBIR_CHECKPOINT_V1 "
SUMMARY_MARKER = "PBIR_SUMMARY_V1 "
SUMMARY_NAME = "PBIR_T4_full_summary.zip"
SESSION = "81a0b83abebef1d6"
ROOT = SESSION + "/reward_mechanism/"
FILES = {"completed.json", "learning_curve.json", "resolved_config.yaml", "result.json"}
ARM = re.compile(
    r"config2?_W[1-6]/portfolio_5stocks2?/W[1-6]/seed_(?:42|123|456)/"
    r"(?:pure_gift|pbir)/generated/ppo_(?:11|29|47)/(?:zero|direct|matched_direct|pbir)"
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def remember(items, key, value):
    if key in items and items[key] != value:
        raise ValueError(f"Conflicting checkpoint contents for {key}")
    items[key] = value


class Downloads(HTMLParser):
    def __init__(self):
        super().__init__()
        self.payloads = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        name = attrs.get("download") or ""
        if tag != "a" or not name.startswith("PBIR_T4_") or not name.endswith(".zip"):
            return
        header, _, payload = (attrs.get("href") or "").partition(",")
        if header != "data:application/zip;base64":
            raise ValueError(f"Missing embedded ZIP for {name}")
        remember(self.payloads, name, base64.b64decode(payload, validate=True))


def checkpoints(notebook):
    records = {}
    links = Downloads()
    for cell in json.loads(notebook.read_text(encoding="utf-8-sig"))["cells"]:
        for output in cell.get("outputs", []):
            if output["output_type"] == "stream":
                for line in "".join(output["text"]).splitlines():
                    if line.startswith((MARKER, SUMMARY_MARKER)):
                        marker, payload = line.split(" ", 1)
                        record = json.loads(payload)
                        if (marker + " " == SUMMARY_MARKER) != (record["name"] == SUMMARY_NAME):
                            raise ValueError(f"Incorrect checkpoint type for {record['name']}")
                        remember(records, record["name"], record)
            else:
                links.feed("".join(output.get("data", {}).get("text/html", [])))
    links.close()
    if not records or records.keys() != links.payloads.keys():
        raise ValueError(f"Missing checkpoint metadata or download link in {notebook}")
    for name, record in records.items():
        data = links.payloads[name]
        if len(data) != record["size"] or digest(data) != record["sha256"]:
            raise ValueError(f"Checkpoint ZIP size or SHA-256 mismatch for {name}")
        yield record, data


def verify_archive(data, record):
    members = {}
    groups = {}
    runtime_name = SESSION + "/runtime.json"
    marker_name = ROOT + ".reward-mechanism-v1"
    summary_name = ROOT + "suite_full_summary.json"
    summary_only = record["name"] == SUMMARY_NAME
    with ZipFile(io.BytesIO(data)) as archive:
        if summary_only and set(archive.namelist()) != {runtime_name, summary_name}:
            raise ValueError("Unexpected members in full summary archive")
        for member in archive.infolist():
            name = member.filename
            if name in members:
                raise ValueError(f"Duplicate ZIP entry: {name}")
            if not summary_only and name not in (runtime_name, marker_name):
                relative = name.removeprefix(ROOT)
                arm_path, _, leaf = relative.rpartition("/")
                if not name.startswith(ROOT) or not ARM.fullmatch(arm_path) or leaf not in FILES:
                    raise ValueError(f"Unexpected checkpoint path: {name}")
                groups.setdefault(arm_path, set()).add(leaf)
            members[name] = archive.read(member)
    runtime = json.loads(members[runtime_name])
    if digest(json.dumps(runtime, sort_keys=True).encode())[:16] != SESSION:
        raise ValueError("Checkpoint belongs to a different experiment environment")
    if summary_only:
        summary = json.loads(members[summary_name])
        if summary["scope"] != "full" or summary["verified_runs"] != 864 or record["runs"] != 864:
            raise ValueError("Full summary does not report the 864-run protocol")
        return members
    if members[marker_name] != b"":
        raise ValueError("Invalid experiment root marker")
    if type(record["runs"]) is not int or not groups or len(groups) != record["runs"]:
        raise ValueError(f"Incorrect run count for {record['name']}")
    for path, leaves in groups.items():
        if leaves != FILES:
            raise ValueError(f"Incomplete arm: {path}")
        prefix = ROOT + path + "/"
        receipt = json.loads(members[prefix + "completed.json"])
        hashes = {key: digest(members[prefix + key]) for key in FILES - {"completed.json"}}
        result = json.loads(members[prefix + "result.json"])
        expected = "/".join([result["target"], result["dataset"], result["window"],
                             f"seed_{result['function_seed']}", result["source_method"],
                             result["score_source"], f"ppo_{result['ppo_seed']}", result["arm"]])
        if (receipt["hashes"] != hashes or receipt["fingerprint"] != result["fingerprint"]
                or not re.fullmatch(r"[0-9a-f]{64}", result["fingerprint"]) or path != expected):
            raise ValueError(f"Receipt, fingerprint or experiment condition mismatch: {path}")
    return members


def recover(notebooks, destination):
    files = {}
    chunks = {}
    for notebook in notebooks:
        for record, data in checkpoints(notebook):
            remember(chunks, record["name"], record["sha256"])
            for path, contents in verify_archive(data, record).items():
                remember(files, path, contents)
    if destination is not None:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Choose a new output directory: {destination}")
        with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
            staging = Path(scratch) / "verified"
            for name, contents in files.items():
                path = staging.joinpath(*PurePosixPath(name).parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(contents)
            staging.rename(destination)
    runs = sum(name.endswith("/completed.json") for name in files)
    return len(chunks.keys() - {SUMMARY_NAME}), runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", type=Path, nargs="+", help="Downloaded .ipynb files with saved cell outputs")
    parser.add_argument("--output", type=Path, help="Restore into a new directory. Omit for verification only.")
    args = parser.parse_args()
    try:
        chunks, runs = recover(args.notebooks, args.output)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, binascii.Error) as exc:
        parser.exit(1, f"Recovery failed: {exc}\n")
    print(f"Verified {chunks} unique checkpoint ZIPs and {runs} unique training receipts.")


if __name__ == "__main__":
    main()
