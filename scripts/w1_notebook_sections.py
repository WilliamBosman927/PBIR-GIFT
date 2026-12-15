"""Append a distinct two-seed section to a verified pilot or read that section offline."""
import argparse
import copy
import json
from pathlib import Path
from build_d2_colab import sha, stash, SECRET
from build_revision_colab import prior_bundle

ARCHIVED="bc50908ea5c1432c98c176c5b42319431174791c76a202d561eb7da462579772"
QUEUE="5b7801222eb29a109c0f873f4831424db0beb4edc899efb5c529a7013fd2f685"
ALIASES={"scope":"w1q_scope","setup":"w1q_setup","status":"w1q_status"}


def data(p):
    return json.loads(p.read_bytes())


def renamed(queue):
    if sha(queue.read_bytes())!=QUEUE: raise ValueError("Use the original verified W1 queue")
    cells=data(queue)["cells"]
    for cell in cells:
        cell["id"]=ALIASES.get(cell["id"],cell["id"])
        cell["metadata"]["id"]=cell["id"]
    return cells


def section(combined,queue):
    expected=renamed(queue)
    cells=combined["cells"]
    if len(cells)!=7+len(expected): raise ValueError("Unexpected number of cells")
    for have,want in zip(cells[7:],expected):
        if (have.get("id",have["metadata"].get("id"))!=want["id"]
                or have["cell_type"]!=want["cell_type"]
                or "".join(have["source"]).strip()!="".join(want["source"]).strip()):
            raise ValueError("Modified queue cell: "+want["id"])
    nb=data(queue)
    for src,dst in zip(cells[7:],nb["cells"]):
        if dst["cell_type"]=="code":
            for k in ("outputs","execution_count"):
                dst[k]=src.get(k,[] if k=="outputs" else None)
            if "executionInfo" in src["metadata"]:
                dst["metadata"]["executionInfo"]=src["metadata"]["executionInfo"]
    return nb


def join(pilot,queue):
    if sha(pilot.read_bytes())!=ARCHIVED:raise ValueError("Pilot identity changed")
    original=data(pilot)
    both=copy.deepcopy(original)
    both["cells"].extend(renamed(queue))
    ids=[x["id"] for x in both["cells"]]
    if len(set(ids))!=len(ids) or ids[8]!="w1q_setup":raise ValueError("Cell ID collision")
    if both["cells"][:7]!=original["cells"] or section(both,queue)!=data(queue):
        raise ValueError("Source notebook changed")
    if prior_bundle(pilot)==prior_bundle(queue):raise ValueError("Expected isolated queue work directory")
    return both


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("append","extract"))
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--queue",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=join(a.input,a.queue) if a.action=="append" else section(data(a.input),a.queue)
    b=json.dumps(result,indent=1,ensure_ascii=False).encode()
    if SECRET.search(b):raise ValueError("Credential-like content")
    stash(a.output,b)
    print(sha(b),len(result["cells"]),len(b))
