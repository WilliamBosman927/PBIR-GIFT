"""Rebuild the code-only paired-panel release. No notebooks, quotes or receipts."""
from hashlib import sha256
from io import BytesIO
import json
import re
from zipfile import ZipFile
from build_d2_handoff_v12 import release
from build_d2_handoff import ROOT, PRIVATE
from build_d2_colab import guard_file, stash
from revision_checkpoints import archive

extras = ("scripts/prepare_d1_counterpart.py","scripts/d2_w1_queue.py","scripts/w1_notebook_sections.py",
          "scripts/audit_d1_d2_design.py","scripts/verify_w1_followup.py","scripts/build_d2_handoff_v13.py",
          "tests/test_w1_followup.py","configs/actions/finsaber_historical_splits.json")


def build():
    files=release()
    files.pop("SOURCE_SHA256.json")
    for key in extras:
        p=ROOT/key
        if p.is_symlink() or not p.resolve().is_relative_to(ROOT): raise ValueError(key)
        files[key]=p.read_bytes()
    files["README.md"]="""# PBIR-GIFT · D1 and D2 research code v1.3

[Six-window protocol](configs/revision/D2_六窗运行.md)

The additional W1 driver joins the two remaining generator seeds (123 and 456) on one T4.
The verifier extracts their cells independently of the pilot, checks each receipt, and permits
the W1 aggregate only with 72 trained policies and all independent baseline records.
The full legacy D1 selection and resolved runs are required to audit the historical design.
The D1 counterpart builder prepares a local copy with its own split ledger and panel records.
No market data, model responses, notebooks, private links, or credentials are provided.
The private study inputs are required for reproduction. Keep the source byte representation
unchanged when reproducing a deployed package. A different hash must never be silently accepted.

Offline entry points from the repository root:

```shell
python scripts/d2_run.py plan --scope full
python scripts/audit_d1_d2_design.py --output results/protocol_check.json
python scripts/verify_w1_followup.py path/to/saved_combined.ipynb --require-complete
python scripts/prepare_d1_counterpart.py
```
""".encode()
    for key,b in files.items():
        guard_file(key,b)
        if PRIVATE.search(b) or re.search(rb"(?:colab\.research\.google\.com/drive|drive\.google\.com/(?:drive/folders|file/d))/[A-Za-z0-9_-]{15,}",b):
            raise ValueError("Private link or material: "+key)
        if key.endswith(".py"):compile(b,key,"exec")
    files["SOURCE_SHA256.json"]=(json.dumps({k:sha256(v).hexdigest() for k,v in sorted(files.items())},
                                            ensure_ascii=False,indent=2)+"\n").encode()
    blob=archive(files)
    with ZipFile(BytesIO(blob)) as z:
        if z.testzip()!=None or any(z.read(k)!=v for k,v in files.items()):raise ValueError("ZIP verification")
    stash(ROOT/"output/PBIR_GIFT_D1_D2_code_v1_3.zip",blob)
    print("Verified code archive:",len(files),sha256(blob).hexdigest())


if __name__=="__main__":
    build()
