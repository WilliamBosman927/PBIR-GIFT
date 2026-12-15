"""Bundle public D2 tools and documentation only, independently of private notebooks."""
from hashlib import sha256
from io import BytesIO
import json
import re
from zipfile import ZipFile

from build_d2_handoff import ROOT, PRIVATE, collect
from build_d2_colab import guard_file, stash
from revision_checkpoints import archive

EXTRA_FILES = (
    "scripts/assemble_d2_batches.py", "scripts/audit_d2_colab.py", "scripts/build_d2_handoff_v12.py",
    "scripts/prepare_d2_followup.py", "scripts/d2_diagnostics.py", "tests/test_d2_colab.py",
    "tests/test_d2_diagnostics.py", "configs/revision/D2_六窗运行.md",
)


def release():
    files = collect()
    files.pop("SOURCE_SHA256.json")
    for n in EXTRA_FILES:
        f = ROOT / n
        if f.is_symlink() or not f.resolve().is_relative_to(ROOT):
            raise ValueError("Invalid source")
        files[n] = f.read_bytes()
    files["README.md"] = ("# PBIR-GIFT / D2 v1.2\n\n"
        "优先阅读 [六窗分批运行与验收](configs/revision/D2_六窗运行.md)。"
        "本包包含程序、冻结实验配置与测试。运行输入和回执单独保管。\n\n"
        "在项目根目录运行 `python scripts/build_d2_handoff_v12.py` 可重建本版源码包。\n").encode()
    for n, data in files.items():
        guard_file(n, data)
        if PRIVATE.search(data) or re.search(rb"(?:colab\.research\.google\.com/drive|drive\.google\.com/file/d)/[\w-]{15,}", data):
            raise ValueError(f"Review source for private content: {n}")
        if n.endswith(".py"):
            compile(data,n,"exec")
    manifest = {n:sha256(data).hexdigest() for n,data in sorted(files.items())}
    files["SOURCE_SHA256.json"] = (json.dumps(manifest,indent=2,ensure_ascii=False)+"\n").encode()
    return files


if __name__ == "__main__":
    items = release()
    blob = archive(items)
    with ZipFile(BytesIO(blob)) as z:
        if z.testzip() is not None or any(z.read(n)!=b for n,b in items.items()):
            raise ValueError("Source archive verification failed")
    dest = ROOT / "output/PBIR_D2_experiment_code_v1_2.zip"
    stash(dest, blob)
    print(len(items),len(blob),sha256(blob).hexdigest(),dest)
