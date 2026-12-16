"""Keep a completed D2 section intact if an existing T4 must host the next window.

The standalone new window is preferred. An append is offline only. The caller
must archive the finished parent and confirm the Drive SHA before any update.
Only the appended setup and following cells may be executed. Never use Run All
on a notebook with older sections.
"""
import argparse
import ast
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
from build_d2_colab import SECRET, collect, sha, stash
from build_revision_colab import notebook_assignments
from d2_parallel_queue import build as build_pair, partition
from d2_window_queue import BUNDLE_ID, build, checked_snapshot, scope, validate


def read(p):
    return json.loads(p.read_bytes())


def identity(cell):
    value = cell.get("id", cell.get("metadata", {}).get("id"))
    if not value or cell.get("metadata", {}).get("id", value) != value:
        raise ValueError("Missing or ambiguous cell ID")
    return (value, cell["cell_type"], "".join(cell["source"]).strip())


def dump(nb, target):
    raw = json.dumps(nb, ensure_ascii=False, indent=1).encode()
    ids = [identity(c)[0] for c in nb["cells"]]
    if SECRET.search(raw) or len(ids)!=len(set(ids)):
        raise ValueError("Credential-like text or repeated cell IDs")
    stash(target, raw)


PAIRS = {"W3W4": ("W3", "W4"), "W5W6": ("W5", "W6")}
COMPLETE_SECTIONS = {*PAIRS.values(), ("W2","W3","W4")}


def alias(template, window):
    if window in PAIRS:
        # Rebuild with the original filename. This also checks the scheduler,
        # launch order, frozen package and the absence of any prior outputs.
        with tempfile.TemporaryDirectory() as td:
            check = Path(td) / template.name
            build_pair(PAIRS[window], check)
            if check.read_bytes() != template.read_bytes():
                raise ValueError("Template differs from frozen paired queue")
        return read(template)["cells"]
    if window not in ["W2","W3","W4","W5","W6"]:
        raise ValueError("Only later D2 windows may be appended")
    nb = read(template)
    if [identity(c)[0] for c in nb["cells"]] != ["scope", "setup", *scope(window), "status"]:
        raise ValueError("Only the complete fresh window belongs here")
    if any(c.get("outputs") or c.get("execution_count") for c in nb["cells"]):
        raise ValueError("Window has run already")
    with tempfile.TemporaryDirectory() as td:
        check = Path(td)/template.name
        build(window, check, [])
        if check.read_bytes() != template.read_bytes():
            raise ValueError("Template differs from frozen queue")
    cells = nb["cells"]
    for c in cells:
        label = c["id"]
        if label in ("setup", "scope", "status"):
            label = window.lower() + "_" + label
        c["id"] = c["metadata"]["id"] = label
    return cells


def split(parent, combined, template, window, target):
    """Extract the new window in its original standalone format with its own outputs."""
    prev, full = read(parent), read(combined)
    k = len(prev["cells"])
    tail = alias(template, window)
    if len(full["cells"]) != k + len(tail):
        raise ValueError("Section count mismatch")
    for have, want in zip(full["cells"][:k], prev["cells"]):
        if identity(have)!=identity(want) or have.get("outputs",[])!=want.get("outputs",[]):
            raise ValueError("An earlier section changed")
    result = read(template)
    for have, want, out in zip(full["cells"][k:], tail, result["cells"]):
        if identity(have)!=identity(want):
            raise ValueError("Appended code changed")
        if out["cell_type"]=="code":
            out["outputs"] = have.get("outputs", [])
            out["execution_count"] = have.get("execution_count")
            if "executionInfo" in have["metadata"]:
                out["metadata"]["executionInfo"] = have["metadata"]["executionInfo"]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)/template.name
        dump(result,p)
        checked_snapshot(p, template)
        blobs = collect([p], BUNDLE_ID)
        if window in PAIRS:
            partition(blobs, PAIRS[window])
        else:
            validate(blobs, window)
    dump(result,target)


def append(parent, final_section, old_template, template, window, target):
    first = PAIRS.get(window, (window,))[0]
    prev = "W" + str(int(first[1:])-1)
    checked_snapshot(final_section, old_template)
    blobs = collect([final_section], BUNDLE_ID)
    fields = notebook_assignments(old_template)
    if "paired_windows" in fields:
        previous = ast.literal_eval(fields["paired_windows"])
        if tuple(previous) not in COMPLETE_SECTIONS or previous[-1] != prev:
            raise ValueError("Unexpected preceding pair")
        bins = partition(blobs, previous)
    else:
        bins = {prev: blobs}
    for name, items in bins.items():
        done, _ = validate(items, name)
        if done != set(scope(name)):
            raise ValueError("Preceding queue incomplete")
    nb, finished = read(parent), read(final_section)
    previous_cells = nb["cells"][-len(finished["cells"]):]
    if len(previous_cells)!=len(finished["cells"]):
        raise ValueError("Preceding queue does not fit")
    for have, expected in zip(previous_cells, finished["cells"]):
        old, kind, code = identity(have)
        orig, exp_kind, exp_code = identity(expected)
        allowed = {orig}
        if orig in ("scope","status","setup"):
            allowed.add(prev.lower()+"_"+orig)
        if (old not in allowed or kind!=exp_kind or code!=exp_code
                or have.get("outputs",[])!=expected.get("outputs",[])):
            raise ValueError("Parent differs from finalized section")
    if "QUEUE_VERIFIED" not in "".join("".join(o.get("text",[])) for o in previous_cells[-1].get("outputs",[])):
        raise ValueError("Wait for the final cell to finish")
    nb["cells"].extend(alias(template, window))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)/"joined.ipynb"
        dump(nb,p)
        clean = Path(td)/"queue.ipynb"
        split(parent, p, template, window, clean)
        if read(clean)["cells"]!=read(template)["cells"]:
            raise ValueError("Queue round trip failed")
    dump(nb,target)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["append","extract"])
    p.add_argument("--window", choices=["W2","W3","W4","W5","W6", *PAIRS], required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--template", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--old-template", type=Path)
    p.add_argument("--final-section", type=Path)
    p.add_argument("--combined", type=Path)
    a = p.parse_args()
    if a.action=="append" and a.old_template and not a.combined:
        append(a.parent, a.final_section or a.parent, a.old_template, a.template, a.window, a.output)
    elif a.action=="extract" and a.combined and not a.old_template:
        split(a.parent, a.combined, a.template, a.window, a.output)
    else:
        p.error("Use --old-template to append, or --combined to extract.")
    print("Verified", a.action, a.window, len(read(a.output)["cells"]), sha(a.output.read_bytes()))
