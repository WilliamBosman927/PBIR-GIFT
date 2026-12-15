"""Build a source-only D2 transfer ZIP. Does not open private inputs or notebooks."""
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from build_d2_colab import SOURCES

EXTRA = """scripts/d2_run.py scripts/d2_intervals.py scripts/d2_traditional.py scripts/d2_import_inputs.py
scripts/build_d2_handoff.py scripts/build_revision_colab.py scripts/extract_colab_checkpoints.py
run_stage_d_ppo_baselines.py tests/test_d2_generate.py tests/test_d2_evaluate.py tests/test_d2_study.py
configs/revision/d2_study_v1.json configs/revision/historical_disjoint_panel_v1.json
configs/revision/historical_disjoint_selection_v1.json requirements.txt
output/D2_Colab实验说明_20261210.md configs/revision/D2_代码移交.md""".split()
PRIVATE=re.compile(rb"sk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY|Bearer [A-Za-z0-9._-]{20,}")


def collect():
    todo=set(SOURCES)|set(EXTRA)
    files={}
    while todo:
        n=todo.pop()
        if n in files: continue
        path=ROOT/n
        if not path.is_file() or not path.resolve().is_relative_to(ROOT) or path.is_symlink():
            raise FileNotFoundError(n)
        if n.startswith(("results/","evidence/","data/")) or path.suffix not in (".py",".txt",".md",".json",".yaml"):
            raise ValueError(f"Non-code file outside whitelist {n}")
        b=path.read_bytes()
        if n=="output/D2_Colab实验说明_20261210.md":
            # The group handoff does not reveal the user's private Drive file id.
            b=re.sub(r"\[打开首轮私有实验笔记本\]\(https://colab.research.google.com/drive/[^)]+\)",
                     "请从自己的非共享 Drive 打开首轮实验笔记本",b.decode("utf-8")).encode()
        if PRIVATE.search(b):
            raise ValueError(f"Credential-like string in {n}")
        files[n]=b
        if path.suffix==".py":
            tree=ast.parse(b,filename=n)
            for node in ast.walk(tree):
                if isinstance(node,ast.Import): mods=[a.name for a in node.names]
                elif isinstance(node,ast.ImportFrom):
                    mods=[node.module or ""]
                    if node.module=="scripts": mods.extend("scripts."+a.name for a in node.names)
                else: continue
                for mod in mods:
                    rel=mod.replace(".","/")+".py"
                    for alt in (rel,"scripts/"+rel):
                        if (ROOT/alt).is_file() and alt not in files: todo.add(alt)
    files["README.md"]=files["configs/revision/D2_代码移交.md"]
    files["requirements-d2.txt"]=b"-r requirements.txt\nhttpx>=0.23,<1\n"
    manifest={n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items())}
    files["SOURCE_SHA256.json"]=(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n").encode()
    return files


def main():
    fs=collect()
    out=ROOT/"output/PBIR_D2_experiment_code_20261210.zip"
    buf=io.BytesIO()
    with ZipFile(buf,"w") as z:
        for n,b in sorted(fs.items()):
            zi=ZipInfo(n,(2026,12,10,0,0,0))
            zi.create_system=3
            zi.external_attr=0o100644<<16
            zi.compress_type=ZIP_DEFLATED
            z.writestr(zi,b)
    b=buf.getvalue()
    stage=out.with_suffix(".building")
    stage.write_bytes(b)
    stage.replace(out)
    print(len(fs),len(b),hashlib.sha256(b).hexdigest(),out)


if __name__=="__main__": main()
