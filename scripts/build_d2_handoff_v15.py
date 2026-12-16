"""Export just the code, protocol and offline tests for the D1/D2 comparison."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from build_d2_colab import guard_file, members, stash
from build_d2_handoff_v14 import PRIVATE_LINK, source_files as base_files
from revision_checkpoints import archive

NEW = (
    "scripts/build_d2_handoff_v15.py", "scripts/prepare_d1_parallel.py",
    "scripts/matched_panel_readout.py", "tests/test_matched_panel_readout.py",
    "tests/test_d1_parallel.py","configs/revision/D1_D2_同步验收.md",
    "configs/revision/historical_disjoint_data.md",
)
INTRO = """# PBIR-GIFT · Matched-panel research code v1.5

Read the [T4 queue guide](configs/revision/D2_单卡并行与验收.md) and
[matched-panel guide](configs/revision/D1_D2_同步验收.md). Run only one
notebook covering a given task. On recovery, check the last saved outputs
before building a new template. Use a single T4 with up to two workers.

Market data, generated functions, model responses, credentials, private links
and notebook artifacts are excluded. Keep both panels' inputs and outputs in
private storage. Offline tests requiring these inputs skip on a clean checkout.
Preserve file bytes when checking the worker digest.

    python -m pytest -q tests/test_d2_parallel_queue.py tests/test_d2_queue_status.py tests/test_d1_parallel.py tests/test_matched_panel_readout.py
    python scripts/build_d2_handoff_v15.py

The combined report requires six verified windows per panel by default.
A common trading date counts once across portfolios, seeds and reward arms.
"""


def source_files():
    files=base_files()
    files.pop("SOURCE_SHA256.json")
    # The historical workspace lists requests in requirements-d2.txt only.
    # Retain the public checkout's base dependency list in the portable ZIP.
    if b"requests>=2.28" not in files["requirements.txt"].splitlines():
        if (b"requests>=2.28" not in files["requirements-d2.txt"].splitlines()
                or files["requirements.txt"].count(b"openai>=1.30")!=1):
            raise ValueError("Changed dependency list")
        files["requirements.txt"]=files["requirements.txt"].replace(
            b"openai>=1.30",b"requests>=2.28\nopenai>=1.30")
    for n in NEW:
        path=ROOT/n
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError("Unexpected source location")
        files[n]=path.read_bytes()
    files["README.md"]=INTRO.encode()
    for name,data in files.items():
        guard_file(name,data)
        if (name.startswith(("private/","results/","data/","evidence/"))
                or (name.startswith("output/") and name!="output/D2_Colab实验说明_20261210.md")
                or Path(name).suffix not in (".py",".md",".json",".yaml",".txt")
                or PRIVATE_LINK.search(data)
                or re.search(rb"(?i)(?:[a-z]:[\\/]+users[\\/]|/(?:Users|home)/)[a-z0-9_.-]+[\\/]",data)):
            raise ValueError("Unexpected private data in "+name)
        if name.endswith(".py"):
            compile(data,name,"exec")
    index={n:sha256(b).hexdigest() for n,b in sorted(files.items())}
    files["SOURCE_SHA256.json"]=(json.dumps(index,indent=2,ensure_ascii=False)+"\n").encode()
    return files


def build(target):
    files=source_files()
    blob=archive(files)
    if members(blob)!=files:
        raise ValueError("ZIP readback mismatch")
    stash(target,blob)
    if target.read_bytes()!=blob:
        raise ValueError("Output changed after write")
    print(len(files),sha256(blob).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"output/PBIR_GIFT_D1_D2_code_v1_5.zip")
    build(p.parse_args().output)
