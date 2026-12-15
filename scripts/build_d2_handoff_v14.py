"""Bundle source and tests for the D2 queue. Exclude all private inputs and outputs."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from build_d2_colab import guard_file, members, stash
from build_d2_handoff_v12 import release
from build_d2_handoff_v13 import extras as v13
from revision_checkpoints import archive

NEW = tuple("""
scripts/build_d2_handoff_v14.py scripts/d2_window_queue.py scripts/d2_parallel_queue.py
scripts/d2_queue_sections.py scripts/d2_queue_status.py scripts/verify_d2_window.py
scripts/d2_progress.py scripts/d2_window_readout.py scripts/d2_window_stats.py
scripts/d2_cash_replay.py scripts/d2_window_archive.py
tests/test_d2_by_window.py tests/test_d2_window_queue.py tests/test_d2_parallel_queue.py
tests/test_d2_queue_sections.py tests/test_d2_queue_status.py tests/test_d2_progress.py
tests/test_d2_window_stats.py tests/test_d2_cash_replay.py tests/test_d2_window_archive.py
configs/revision/D2_单卡并行与验收.md
""".split())
NOTICE = """# PBIR-GIFT research code v1.4

Read the [single-T4 workflow](configs/revision/D2_单卡并行与验收.md) and
[study protocol](configs/revision/D2_六窗运行.md) before starting a job.

This archive contains source, configuration and offline tests. It does not
include market data, model responses, credentials, notebook outputs, private
links or historical receipts. Use authorized local inputs. Preserve line endings
when reproducing the package digest.

    python scripts/d2_run.py plan --scope full
    python -m pytest -q tests/test_d2_queue_status.py tests/test_d2_parallel_queue.py

The D1 adapter uses its own calendar-checked stock data. Do not import D2
functions or selection records into D1. The W1 pilot and later submissions
have separate audit routes. A receipt and its unpacked copy represent the
same training run.
"""
PRIVATE_LINK = re.compile(rb"(?:colab\.research\.google\.com/drive|drive\.google\.com/(?:drive/folders|file/d)|docs\.google\.com/\w+/d)/[A-Za-z0-9_-]{15,}")


def source_files():
    files = release()
    files.pop("SOURCE_SHA256.json")
    for name in v13+NEW:
        path = ROOT/name
        if (path.is_symlink() or not path.resolve().is_relative_to(ROOT)
                or path.suffix not in (".py",".md",".txt",".json",".yaml")):
            raise ValueError("Unexpected source path: " + name)
        files[name] = path.read_bytes()
    files["requirements-d2.txt"] = (ROOT/"requirements-d2.txt").read_bytes()
    files["README.md"] = NOTICE.encode()
    for n,content in files.items():
        guard_file(n,content)
        if (n.startswith(("results/", "data/", "private/", "evidence/")) or PRIVATE_LINK.search(content)
                or re.search(rb"(?i)(?:[a-z]:[\\/]+Users[\\/]|/(?:Users|home)/)[a-z0-9_.-]+[\\/]",content)):
            raise ValueError("Private path or link in " + n)
        if n.endswith(".py"):
            compile(content,n,"exec")
    manifest = {n:sha256(b).hexdigest() for n,b in sorted(files.items())}
    files["SOURCE_SHA256.json"] = (json.dumps(manifest,indent=2,ensure_ascii=False)+"\n").encode()
    return files


def build(target):
    files = source_files()
    blob = archive(files)
    if members(blob)!=files:
        raise ValueError("Systematic archive readback failed")
    stash(target,blob)
    if target.read_bytes()!=blob:
        raise ValueError("Archive hash changed")
    print(len(files),sha256(blob).hexdigest())


if __name__=="__main__":
    build(ROOT/"output/PBIR_GIFT_D1_D2_code_v1_4.zip")
