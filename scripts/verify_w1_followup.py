"""Offline W1 queue intake. Report only when the two followup seeds are both complete."""
from pathlib import Path
import argparse
import json
import sys
import subprocess

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from w1_notebook_sections import data, section
from build_d2_colab import sha, stash
from d2_w1_queue import build, UNITS
from audit_d2_colab import audit
from assemble_d2_batches import assemble
from d2_diagnostics import analyze
from audit_d1_d2_design import audit as design_audit

OUT=ROOT/"results/d2_w1_followup_20261212"
FOLDER=ROOT/"output/PBIR_D2_T4_followup_20261212_private"
QUEUE=FOLDER/"PBIR_D2_W1_f123_f456_T4_Queue.ipynb"


def process(snapshots, output=OUT, queue_template=None):
    extracted=[]
    for file in snapshots:
        if queue_template:
            from d2_window_queue import checked_snapshot, validate, BUNDLE_ID
            from build_d2_colab import collect
            checked_snapshot(file, queue_template)
            validate(collect([file], BUNDLE_ID), "W1")
            extracted.append(file)
            continue
        src=data(file)
        part=section(src,QUEUE)
        prefix=sha(file.read_bytes())[:16]
        target=output/"snapshots"/f"queue_{prefix}.ipynb"
        stash(target,json.dumps(part,indent=1,ensure_ascii=False).encode())
        extracted.append(target)
    build(FOLDER,None,extracted,output)
    completed=[]
    for s in (123,456):
        subset=output/f"f{s}"
        r=audit(subset,QUEUE,"W1",s)
        count=len(r["verified_units"])
        print("W1",s,"archived units",len(r["completed"]),"verified arms",count,"/ 24")
        if count==24 and len(r["completed"])==8 and not r["partial"] and not r["no_saved_output"]:
            completed.extend(r["completed"])
            stash(subset/"verified_units.json",(json.dumps(r,ensure_ascii=False,indent=2)+"\n").encode())
    if set(completed)!=set(UNITS):
        print("PENDING: incomplete W1. No final estimate produced.")
        return False
    tree=output/"analysis_input"
    count,n=assemble(output/"batch_index.json",tree,"w1")
    if count!=28: raise ValueError("Missing W1 units")
    print("Merged verified W1 units, files:",count,n)
    report=analyze(tree,tree,"w1")
    subprocess.run([sys.executable,str(ROOT/"scripts/d2_intervals.py"),"--scope","w1",
              "--results-root",str(tree),"--output",str(report/"paired_date_block_intervals.json")],check=True,cwd=ROOT)
    result=design_audit(tree,True)
    stash(report/"d1_d2_design_w1.json",(json.dumps(result,indent=2,ensure_ascii=False)+"\n").encode())
    print("W1 verified. Results:",report)
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshots",type=Path,nargs="+")
    p.add_argument("--queue-template",type=Path,
                   help="Original local template for a standalone d2_window_queue.py continuation")
    p.add_argument("--require-complete",action="store_true")
    a=p.parse_args()
    if not process(a.snapshots,queue_template=a.queue_template) and a.require_complete:sys.exit(2)
