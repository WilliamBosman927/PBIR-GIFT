"""Import only the three hash-pinned private D2 inputs; never execute notebook code."""
import argparse
import ast
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def read_private(src, names):
    if src.is_dir():
        folder=src
        if not all((src/k).is_file() for k in names):
            folder=src/"data/revision/historical_disjoint_v1"
        return {k:(folder/k).read_bytes() for k in names}
    if src.suffix.lower()==".ipynb":
        vals={}
        for c in json.loads(src.read_bytes()).get("cells",[]):
            txt="".join(c.get("source",[]))
            if c.get("cell_type")!="code" or "BUNDLE_SHA" not in txt or "BUNDLE" not in txt:
                continue
            for node in ast.parse(txt).body:
                if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                    key=node.targets[0].id
                    if key in {"BUNDLE","BUNDLE_SHA"}:
                        if key in vals: raise ValueError("Duplicate embedded input declaration")
                        vals[key]=ast.literal_eval(node.value)
        b=base64.b64decode(vals["BUNDLE"],validate=True)
        if sha256(b).hexdigest()!=vals["BUNDLE_SHA"]: raise ValueError("Notebook payload changed")
        src=io.BytesIO(b)
    with ZipFile(src) as z:
        out={}
        for k in names:
            matches=[i for i in z.infolist() if i.filename.split("/")[-1]==k and i.file_size<5_000_000]
            if len(matches)!=1: raise ValueError(f"Missing/ambiguous {k}. Use the private input package or D2 notebook.")
            out[k]=z.read(matches[0])
        return out


def install(src, root):
    plan=json.loads((root/"configs/revision/d2_study_v1.json").read_bytes())
    hashes=plan["hashes"]
    if set(hashes)!={"portfolio_historical_d2.pkl","provenance.json","splits.json"}:
        raise ValueError("Unexpected input list")
    fs=read_private(src,hashes)
    base=root/"data"/"revision"/"historical_disjoint_v1"
    for name,b in fs.items():
        if sha256(b).hexdigest()!=hashes[name]: raise ValueError(f"Hash mismatch for {name}")
        if (base/name).exists() and (base/name).read_bytes()!=b: raise ValueError(f"Refusing to overwrite {name}")
    base.mkdir(parents=True,exist_ok=True)
    for name,b in fs.items():
        p=base/name
        if not p.exists():
            with tempfile.NamedTemporaryFile(dir=base,delete=False) as h:
                h.write(b)
                tmp=Path(h.name)
            try:
                if not p.exists(): tmp.replace(p)
                elif p.read_bytes()!=b: raise ValueError(f"Conflicting {name}")
            finally: tmp.unlink(missing_ok=True)
    print("Verified 3 private input hashes",base)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path,help="Downloaded D2 private notebook, private input ZIP, or data folder")
    install(ap.parse_args().source,ROOT)
