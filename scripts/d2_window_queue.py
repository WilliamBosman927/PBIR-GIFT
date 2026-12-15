"""Build or audit a private, resumable Colab queue for one frozen D2 window."""
import argparse
import inspect
import json
from pathlib import Path

from build_d2_colab import (SECRET, SETUP, Session, checkpoint, collect, export_prefix,
                            labels, parse_label, sha, stash)
from build_revision_colab import literal, make_cell, prior_bundle
from d2_w1_queue import RUNTIME, FOLLOWUP_SHA256, check_queue

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "output/PBIR_D2_T4_followup_20261212_private"
BUNDLE_ID = FOLLOWUP_SHA256
# Preserve W1 package versions in the same order used in the deployed notebooks.
# This contains no paths, training inputs or model outputs.
PILOT_RUNTIME = {"gpu": "Tesla T4", "packages": {
    "PyYAML": "6.0.4", "matplotlib": "3.10.0", "numpy": "2.4.6", "openai": "2.54.0",
    "pandas": "2.2.3", "scipy": "1.16.3", "shap": "0.54.1", "torch": "2.14.1+cu130",
    "xgboost": "3.4.1"}, "python": "3.13.18"}


def scope(window):
    batches = (123, 456) if window == "W1" else (42, 123, 456)
    return [u for seed in batches for u in labels(window, seed)]


def check_sources(window):
    blob = check_queue(FOLDER)
    if sha(blob) != BUNDLE_ID:
        raise ValueError("Frozen project has changed")
    plan = json.loads((FOLDER/"manifest.json").read_bytes())
    units = []
    for b in plan["batches"]:
        if b["window"] == window:
            p = FOLDER/b["notebook"]
            if sha(p.read_bytes()) != b["sha256"] or prior_bundle(p) != blob:
                raise ValueError("Template mismatch")
            units += b["units"]
    if units != scope(window):
        raise ValueError("Window schedule differs from deployed batches")
    return blob


# Reuse the pinned subprocess launcher and receipt code exactly. Replace only
# the per-source UI lookup with a queue-scoped value. The frozen archive, model
# worker, scoring process, and Colab's userdata module are all left untouched.
def driver():
    body = inspect.getsource(Session.run)
    start = body.index("            if self.secret_unavailable:")
    end = body.index('        print("D2_START"', start)
    body = body[:start] + '            env["DASHSCOPE_API_KEY"] = credential\n' + body[end:]
    if "userdata" in body or body.count("= credential") != 1:
        raise ValueError("Unexpected launcher")
    return '''
from datetime import datetime, timezone
import os, subprocess
from build_d2_colab import group, parse_label, batch_prefix, SECRET

def prepare(s, schedule, expected_runtime, restored):
    if s.runtime != expected_runtime or s.done != set(restored):
        raise RuntimeError("Unexpected Colab environment or restored units")
    waiting = [u for u in schedule if u not in s.done]
    generators = [u for u in waiting if "__source_" in u]
    credential = None
    if generators:
        from google.colab import userdata
        credential = userdata.get("DASHSCOPE_API_KEY")
        if not credential:
            raise RuntimeError("Colab Secret required before execution")
''' + body + '''
    def dispatch(label):
        nonlocal credential
        try:
            if not waiting or label != waiting[0] or label in s.done or s.runtime != expected_runtime:
                raise RuntimeError("Out of order or already complete")
            print("QUEUE_BEGIN", label, datetime.now(timezone.utc).isoformat(), flush=True)
            if label in generators:
                if not credential:
                    raise RuntimeError("Stopped. Resume from verified checkpoints.")
                run(s, label)
                if label == generators[-1]:
                    credential = None
            else:
                s.run(label)
            if label not in s.done:
                raise RuntimeError("Missing prerequisite or incomplete unit")
            waiting.pop(0)
            print("QUEUE_DONE", label, datetime.now(timezone.utc).isoformat(),
                  len(s.done), "/", len(schedule), flush=True)
        except BaseException:
            credential = None
            raise
    print("QUEUE_READY", len(waiting), "pending", len(generators), "sources", flush=True)
    return dispatch
run_unit = prepare(session, schedule, expected_runtime, restored_units)
'''


def validate(blobs, window):
    runtime = json.loads(RUNTIME.read_bytes())["runtime"] if RUNTIME.exists() else PILOT_RUNTIME
    if runtime != PILOT_RUNTIME:
        raise ValueError("Pilot runtime differs from frozen reference")
    units = scope(window)
    done, seen = set(), {}
    for blob in blobs:
        meta, fs = checkpoint(blob, BUNDLE_ID)
        u = meta["label"]
        if u not in units or meta["runtime"] != runtime:
            raise ValueError("Different window, device or software")
        if meta["complete"]:
            if u in done:
                raise ValueError("Duplicate completion")
            done.add(u)
        for n, v in fs.items():
            if seen.setdefault(n, v) != v:
                raise ValueError("Conflicting progress")
    if done != set(units[:len(done)]):
        raise ValueError("Non-sequential completion")
    return done, runtime


def build(window, target, paths):
    source = check_sources(window)
    blobs = collect(paths, BUNDLE_ID)
    done, runtime = validate(blobs, window)
    if window == "W1" and not set(scope(window)[:4]) <= done:
        raise ValueError("Preserve the verified W1/123 direct source first")
    todo = [u for u in scope(window) if u not in done]
    if not todo:
        raise ValueError("Window complete")
    setup = ("#@title 校验原包和断点，在启动时读取一次 Colab Secrets\n"
             f"BUNDLE_SHA = {BUNDLE_ID!r}\nBUNDLE = " + literal(source) + "\nRESTORE = [\n"
             + "".join(f"({sha(b)!r}, " + literal(b) + "),\n" for b in blobs) + "]\n" + SETUP
             + f"\nschedule = {scope(window)!r}\nexpected_runtime = {runtime!r}\n"
             + f"restored_units = {sorted(done)!r}\n" + driver())
    info = (f"# D2 · {window} · Tesla T4\n已恢复 {len(done)} 个单元。本次仅执行剩余 {len(todo)} 个单元，"
            f"含 {sum('__source_' in u for u in todo)} 个函数来源和 {4*sum('__arms_' in u for u in todo)} 条四臂策略。"
            "启动时读取一次 DASHSCOPE_API_KEY，仅供生成进程使用。请保留输出。断线后用最新笔记本构建新的续跑本，避免重复调用。")
    cells = [make_cell("markdown", "scope", info), make_cell("code", "setup", setup)]
    for u in todo:
        cells.append(make_cell("code", u, f"#@title {u}\nrun_unit({u!r})\n"))
    cells.append(make_cell("code", "status", """#@title 核对全部回执
if session.done != set(schedule):
    raise RuntimeError("Incomplete queue")
del run_unit
print("QUEUE_VERIFIED", sorted(session.done))
"""))
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={"accelerator":"GPU",
        "colab":{"gpuType":"T4","name":target.name,"provenance":[]},
        "kernelspec":{"name":"python3","display_name":"Python 3"}})
    raw = json.dumps(nb, indent=1, ensure_ascii=False).encode()
    if SECRET.search(raw):
        raise ValueError("Credential-like content")
    stash(target, raw)
    if prior_bundle(target) != source or collect([target], BUNDLE_ID) != blobs:
        raise ValueError("Round-trip failed")
    print("Built", window, sha(raw), "restored", len(done), "remaining", len(todo), "next", todo[0])


def checked_snapshot(live, template):
    a, b = (json.loads(p.read_bytes())["cells"] for p in (live, template))
    if len(a) != len(b):
        raise ValueError("Unexpected notebook length")
    for x, y in zip(a, b):
        if (x.get("id", x["metadata"].get("id")) != y["id"] or x["cell_type"] != y["cell_type"]
                or "".join(x["source"]).strip() != "".join(y["source"]).strip()):
            raise ValueError("Changed cell " + y["id"])
    if sha(prior_bundle(live)) != BUNDLE_ID:
        raise ValueError("Package mismatch")
    return live


def extract(window, live, template, output):
    import ast
    from audit_d2_colab import audit
    from build_revision_colab import notebook_assignments
    check_sources(window)
    blobs = collect([checked_snapshot(live, template)], BUNDLE_ID)
    fields = notebook_assignments(template)
    if "paired_windows" in fields:
        from d2_parallel_queue import partition
        bins = partition(blobs, ast.literal_eval(fields["paired_windows"]))
        if window not in bins:
            raise ValueError("Requested window is not in this paired template")
        blobs = bins[window]
    done, _ = validate(blobs, window)
    for blob in blobs:
        meta, fs = checkpoint(blob, BUNDLE_ID)
        label = meta["label"]
        root = output / f"f{parse_label(label)[1]}" / "runs"
        for name, val in fs.items():
            stash(root/name, val)
        stash(root/"receipts"/(export_prefix(label)+label+"_"+sha(blob)[:16]+".zip"),blob)
    for s in sorted({parse_label(u)[1] for u in scope(window)}):
        row = audit(output/f"f{s}", template, window, s)
        print(window, s, "completed", len(row["completed"]), "partial", row["partial"],
              "verified arms", sum(r["arm"] in ("pbir","direct","zero","matched_direct") for r in row["verified_units"]))
    print("Complete units", len(done), "/", len(scope(window)))
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window", required=True, choices=[f"W{i}" for i in range(1,7)])
    ap.add_argument("--template", required=True, type=Path)
    ap.add_argument("--resume", nargs="+", type=Path, default=[])
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--extract", type=Path)
    args = ap.parse_args()
    if args.snapshot and args.extract and not args.resume:
        extract(args.window, args.snapshot, args.template, args.extract)
    elif not args.snapshot and not args.extract:
        build(args.window, args.template, args.resume)
    else:
        ap.error("Use --snapshot and --extract together, or --resume for building")
