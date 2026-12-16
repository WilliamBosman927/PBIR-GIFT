"""Offline D2 queue progress and elapsed time from a saved Colab snapshot.

Counts require signed-off checkpoint content, not a progress message. Operational
timings may be absent after a reconnect. They never enter the financial analysis.
"""
import argparse
import ast
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT)]
from build_d2_colab import checkpoint, collect, parse_label, sha, stash
from build_revision_colab import notebook_assignments
from d2_parallel_queue import partition
from d2_window_queue import BUNDLE_ID, checked_snapshot, scope, validate


def kind(u):
    return parse_label(u)[2].split("_")[0]


def streams(nb):
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            if o["output_type"] == "stream":
                yield from "".join(o.get("text", [])).splitlines()


def elapsed(lines, planned, accepted):
    begins, ends, pairs, widths, failures = {}, {}, [], {}, []
    for line in lines:
        a = line.split()
        if not a:
            continue
        if a[0] in ("QUEUE_BEGIN", "QUEUE_DONE"):
            k = a[1]
            if k not in planned:
                raise ValueError("Timing for foreign task")
            target = begins if a[0]=="QUEUE_BEGIN" else ends
            timestamp = datetime.fromisoformat(a[2])
            if timestamp.tzinfo is None or target.setdefault(k,timestamp) != timestamp:
                raise ValueError("Conflicting or undated log")
        elif a[0] in ("D2_FAILED", "D2_PENDING"):
            failures.append(a[1])
        elif a[0]=="PAIR_START":
            pos = a.index("workers")
            labels = tuple(a[1:pos])
            if labels not in planned.values() or int(a[pos+1]) not in (1,2):
                raise ValueError("Unexpected worker count or pair")
            widths[labels] = int(a[pos+1])
        elif a[0]=="PAIR_DONE":
            pos = a.index("elapsed_s")
            labels = tuple(a[1:pos])
            seconds = float(a[pos+1])
            if labels not in planned.values() or not math.isfinite(seconds) or seconds<=0:
                raise ValueError("Unexpected pair duration")
            if set(labels)<=accepted:
                pairs.append(dict(labels=labels, workers=widths.get(labels), seconds=seconds))
    jobs = []
    for k, stop in ends.items():
        if k not in begins or k not in accepted:
            continue
        duration = (stop-begins[k]).total_seconds()
        if duration <= 0:
            raise ValueError("Impossible job duration")
        jobs.append(dict(label=k,kind=kind(k),started=begins[k].isoformat(),ended=stop.isoformat(),
                         seconds=round(duration,3)))
    return dict(jobs=jobs,pairs=pairs,started_without_receipt=sorted(set(begins)-accepted),
                failed_or_pending=sorted(set(failures)),logged_end_missing_receipt=sorted(set(ends)-accepted))


def forecast(order, done, jobs):
    """Within-queue estimate using only completed units of the same work type.
    Timing is anchored to the last completed unit, with no deduction for progress
    since that time. Suppress extrapolation when samples are missing.
    """
    if not jobs or not order or any(len(row)!=1 for row in order):
        return None
    remaining = [row[0] for row in order if row[0] not in done]
    if not remaining or len(jobs) != sum(k[0] in done for k in order):
        return None
    times = {k:[j["seconds"] for j in jobs if j["kind"]==k] for k in set(map(kind,remaining))}
    if not all(times.values()):
        return None
    seconds = sum(median(times[kind(u)]) for u in remaining)
    at = max(datetime.fromisoformat(j["ended"]) for j in jobs)
    return dict(anchor_utc=at.isoformat(),estimated_end_utc=(at+timedelta(seconds=seconds)).isoformat(),
                seconds_from_anchor=round(seconds),samples_by_type={k:len(v) for k,v in sorted(times.items())})


def inspect_queue(template, snapshot):
    fields = notebook_assignments(template)
    blobs = collect([checked_snapshot(snapshot,template)], BUNDLE_ID)
    restored = set(ast.literal_eval(fields["restored_units"]))
    if "paired_windows" in fields:
        windows = ast.literal_eval(fields["paired_windows"])
        bins = partition(blobs, windows)
        order = ast.literal_eval(fields["order"])
    else:
        tasks = ast.literal_eval(fields["schedule"])
        w = parse_label(tasks[0])[0]
        if scope(w)!=tasks:
            raise ValueError("Schedule mismatch")
        bins = {w:blobs}
        order = [(k,) for k in tasks if k not in restored]
    nb = json.loads(snapshot.read_bytes())
    report, all_done = {}, set()
    planned = {k:pair for pair in order for k in pair}
    if (len(planned)!=sum(map(len,order)) or set(planned)&restored or
            set(planned)|restored != {u for w in bins for u in scope(w)}):
        raise ValueError("Inconsistent recovered schedule")
    for w, items in bins.items():
        done,_ = validate(items,w)
        all_done.update(done)
        files = {}
        for b in items:
            meta, fs = checkpoint(b, BUNDLE_ID)
            if "__source_" in meta["label"] and meta["label"] not in done:
                files.update(fs)
        report[w] = dict(completed_units=len(done),expected_units=len(scope(w)),
                         complete_sources=sum(kind(u)=="source" for u in done),
                         four_arm_paths=4*sum(kind(u)=="arms" for u in done),
                         next_unconfirmed=next((u for u in scope(w) if u not in done),None),
                         partial_responses=sum("/response_" in k for k in files),
                         partial_feedback=sum(k.endswith("/feedback.json") for k in files),
                         partial_candidates=sum("/train_" in k and "failure_" not in k for k in files))
    if not restored<=all_done:
        raise ValueError("Missing restored receipts")
    timing = elapsed(streams(nb),planned,all_done)
    errors = [dict(cell=c.get("id",c["metadata"].get("id")),error=o.get("ename","unspecified"))
              for c in nb["cells"] for o in c.get("outputs",[]) if o["output_type"]=="error"]
    finished = not errors and all_done==set(planned)|restored and any(
        x.startswith("QUEUE_VERIFIED ") for x in streams(nb))
    projection = None if errors or timing["failed_or_pending"] else forecast(order,all_done,timing["jobs"])
    return dict(snapshot_sha256=sha(snapshot.read_bytes()),template_sha256=sha(template.read_bytes()),
                windows=report,errors=errors,queue_finished=finished,serial_projection=projection,**timing)


def comparison(pair_status, single_status):
    """Descriptive throughput proxy. Different windows need not cost the same."""
    if len(single_status["windows"])!=1 or len(pair_status["windows"]) not in (2,3):
        raise ValueError("One paired and one single run required")
    exact = {parse_label(j["label"])[1:]:j["seconds"] for j in single_status["jobs"]}
    totals = {}
    for row in pair_status["pairs"]:
        ids = [parse_label(k)[1:] for k in row["labels"]]
        if row["workers"]!=2 or len(ids)!=2 or any(k not in exact for k in ids):
            continue
        if ids[0]!=ids[1]:
            continue
        name = kind(row["labels"][0])
        for tag in ("overall",name):
            val = totals.setdefault(tag, dict(n=0,serial_proxy_s=0,paired_s=0))
            val["n"] += 1
            val["serial_proxy_s"] += sum(exact[k] for k in ids)
            val["paired_s"] += row["seconds"]
    for d in totals.values():
        d["speed_ratio"] = round(d["serial_proxy_s"]/d["paired_s"],3)
        for k in ("serial_proxy_s","paired_s"):
            d[k] = round(d[k],2)
    return totals


def throughput_by_kind(status, reference):
    """Use median W2 unit times for mixed-seed dual launches, never cached work."""
    if len(reference["windows"])!=1 or len(status["windows"]) not in (2,3):
        raise ValueError("A serial reference and a multi-window run are required")
    known = {}
    for job in reference["jobs"]:
        known.setdefault(kind(job["label"]), []).append(job["seconds"])
    proxy = {k:median(v) for k,v in known.items()}
    rows = {}
    for batch in status["pairs"]:
        ks = [kind(u) for u in batch["labels"]]
        if len(ks)!=2 or batch["workers"]!=2 or any(k not in proxy for k in ks):
            continue
        for group in ("all", "+".join(sorted(ks))):
            entry = rows.setdefault(group,dict(n=0,proxy_s=0.,actual_s=0.))
            entry["n"] += 1
            entry["proxy_s"] += sum(proxy[k] for k in ks)
            entry["actual_s"] += batch["seconds"]
    for row in rows.values():
        row["ratio"] = round(row["proxy_s"]/row["actual_s"],3)
        for key in ("proxy_s","actual_s"):
            row[key] = round(row[key],2)
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["snapshot","template","reference-snapshot","reference-template","output"]:
        p.add_argument("--"+key,type=Path,required=key in ("template","snapshot"))
    a = p.parse_args()
    if bool(a.reference_template)!=bool(a.reference_snapshot):
        p.error("A reference requires both the template and the snapshot")
    report = inspect_queue(a.template,a.snapshot)
    if a.reference_snapshot:
        ref = inspect_queue(a.reference_template,a.reference_snapshot)
        report["paired_throughput_vs_single"] = comparison(report,ref)
        report["throughput_by_kind"] = throughput_by_kind(report,ref)
        report["reference_snapshot_sha256"] = ref["snapshot_sha256"]
    if a.output:
        stash(a.output,(json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps({k:v for k,v in report.items() if k not in (
        "jobs","pairs","template_sha256","snapshot_sha256","reference_snapshot_sha256")},allow_nan=False))
