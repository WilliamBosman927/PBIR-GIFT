"""Join W1/123 and W1/456 on one T4. No change to training code or trial identity."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_d2_colab import (checkpoint, collect, export_prefix, labels, parse_label,
                            sha, stash, project_bundle, SETUP, SECRET, members)
from build_revision_colab import prior_bundle, make_cell, literal

SEEDS = (123, 456)
UNITS = [u for s in SEEDS for u in labels("W1", s)]
RUNTIME = ROOT / "results/d2_w1_paired_20261212/analysis_input/assembly.json"
PILOT = ROOT / "output/PBIR_D2_W1_Paired_T4_20261212.ipynb"
FOLLOWUP_SHA256 = "24a260342ac5041fb6a5d0e9f836828991add925c9a9ed6a2be580974bad1765"
PILOT_SHA256 = "b3648f1b9aa8052f06ce6ec212c52e966cfa5e30553e7d17085bf4662c59394c"


def check_queue(folder):
    manifest = json.loads((folder/"manifest.json").read_bytes())
    source = project_bundle()
    if sha(source) != FOLLOWUP_SHA256 or sha(source) != manifest["summary"]["bundle_sha256"]:
        raise ValueError("Unexpected D2 worker or market inputs")
    for s in SEEDS:
        b, = [b for b in manifest["batches"] if (b["window"], b["function_seed"]) == ("W1",s)]
        p = folder/b["notebook"]
        if (sha(p.read_bytes())!=b["sha256"] or prior_bundle(p)!=source
            or b["units"]!=labels("W1",s) or b["baselines"]):
            raise ValueError("Changed batch file")
    # Pin the two reviewed edits (multi-seed notebook driver and report-only CLI).
    # Code-only checkouts have no private pilot. The exact follow-up bundle
    # digest above still pins all worker files and study inputs in this case.
    if not PILOT.exists():
        return source
    pilot = prior_bundle(PILOT)
    if sha(pilot) != PILOT_SHA256:
        raise ValueError("Different pilot deployment")
    old = members(pilot)
    new = members(source)
    allow = {
        "scripts/build_d2_colab.py": ("20552185833e8afae1c2c0d5c17dec40b284343013cbe2ad0b2f97a49fb170fb",
                                      "3450f0c7eab70991147a50ce7b978bc7f82bb017705f0cc0fd7e0bc607c3c65b"),
        "scripts/d2_evaluate.py": ("46b84999d02f818f5427860b26145343caf88f7ead1aa1f7d30b52a230f16915",
                                  "f593ffd0dae5353365dd63e694f790e6cdd10b9df50139b049d739e34c44a818"),
    }
    for k in set(old) | set(new):
        if old.get(k)!=new.get(k) and (sha(old[k]),sha(new[k]))!=allow.get(k):
            raise ValueError("Pilot mismatch: "+k)
    return source


def split_receipts(blobs, identity, output=None):
    checked, done, seen = [], set(), {}
    for blob in blobs:
        meta, fs = checkpoint(blob, identity)
        name = meta["label"]
        if name not in UNITS: raise ValueError("Output unrelated to queue")
        if meta["runtime"] != json.loads(RUNTIME.read_bytes())["runtime"]:
            raise ValueError("Runtime differs from pilot")
        if meta["complete"]:
            if name in done: raise ValueError("Duplicate completed unit")
            done.add(name)
        for k,v in fs.items():
            if seen.setdefault(k,v) != v: raise ValueError("Conflicting paths")
        checked.append((name,fs,blob))
    if output:
        for name,fs,blob in checked:
            root = output/("f"+str(parse_label(name)[1]))/"runs"
            for key,v in fs.items(): stash(root/key,v)
            stash(root/"receipts"/(export_prefix(name)+name+"_"+sha(blob)[:16]+".zip"),blob)
    return done


def build(folder, target, snapshots, output):
    source=check_queue(folder)
    identity=sha(source)
    blobs=collect(snapshots,identity) if snapshots else []
    done=split_receipts(blobs, identity, output)
    if target:
        setup="#@title 核对设备、历史版本及任务范围\nBUNDLE_SHA = "+repr(identity)+"\nBUNDLE = "+literal(source)+"\nRESTORE = [\n"+"".join(
               "("+repr(sha(b))+", "+literal(b)+"),\n" for b in blobs)+"]\n"+SETUP
        setup += "\nexpected_runtime = "+repr(json.loads(RUNTIME.read_bytes())["runtime"])+"\n"
        setup += "schedule = "+repr(UNITS)+"\n"
        setup += """
from datetime import datetime, timezone
import time
def run_unit(name):
    if session.runtime != expected_runtime or name not in schedule:
        raise RuntimeError("Unexpected accelerator, runtime or queue entry")
    print("W1_BEGIN", name, datetime.now(timezone.utc).isoformat(),flush=True)
    session.run(name)
    # Session.run returns without starting a process only if a prerequisite
    # is missing or Colab's local secret lookup timed out. Never retry an API call.
    if name not in session.done and "__source_" in name and not session.secret_unavailable:
        time.sleep(4)
        session.run(name)
    if name not in session.done:
        raise RuntimeError("Pending W1 unit. Keep saved progress and resume from this unit.")
    print("W1_DONE",name,datetime.now(timezone.utc).isoformat(),len(session.done),"/",len(schedule),flush=True)
if session.runtime != expected_runtime:
    raise RuntimeError("W1 device or runtime has changed")
"""
        cells=[make_cell("markdown","scope","# D2 · W1 两批连续训练 · T4\n只运行生成种子 123、456。四份入选函数，各用 11、29、47 训练四臂。共 48 条策略。复用种子 42 的独立基线。仅生成阶段从 Colab Secrets 读取 DASHSCOPE_API_KEY。每个单元均保留原始回执。"),
               make_cell("code","setup",setup)]
        for s in SEEDS:
            batch=labels("W1",s)
            for u in batch:
                if u not in done: cells.append(make_cell("code",u,f"#@title {u}\nrun_unit({u!r})\n"))
            cells.append(make_cell("code",f"status_{s}",f"#@title 验收种子 {s} 的 8 项任务\nif not set({batch!r}) <= session.done: raise RuntimeError('Incomplete seed {s}')\nprint('W1_BATCH_OK', {s}, '24/24')\n"))
        cells.append(make_cell("code","status","#@title 汇总已验证的任务\nif set(schedule) != session.done: raise RuntimeError('Incomplete W1 queue')\nprint('D2_VERIFIED', sorted(session.done), '48/48')\n"))
        notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={"accelerator":"GPU","colab":{"gpuType":"T4","name":target.name,"provenance":[]},"kernelspec":{"name":"python3","display_name":"Python 3"}})
        raw=json.dumps(notebook,indent=1,ensure_ascii=False).encode()
        if SECRET.search(raw): raise ValueError("Credential-like content")
        stash(target,raw)
        assert prior_bundle(target)==source
        print("Queue",sha(raw),len(raw),"package",identity)
    print("Checkpoints",len(blobs),"complete",sorted(done),"pending",len(set(UNITS)-done))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--resume",type=Path,nargs="+",default=[])
    p.add_argument("--extract",type=Path)
    a=p.parse_args()
    if not a.output and not (a.extract and a.resume):p.error("Specify output or extract with resume")
    build(a.folder,a.output,a.resume,a.extract)
