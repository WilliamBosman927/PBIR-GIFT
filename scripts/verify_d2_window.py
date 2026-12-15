"""Intake of a complete D2 window from a standalone or paired Colab queue, without training.

The original W1 pilot and two later seeds have separate batch locations. Their
existing verifier remains the entry point for W1. Paired queues are verified
as a whole before extracting one specified window at a time.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from assemble_d2_batches import assemble
from build_d2_colab import FUNCTION_SEEDS, WINDOWS, sha, stash
from d2_diagnostics import analyze, read_table
from d2_intervals import intervals
from d2_window_queue import BUNDLE_ID, extract, scope


def payload(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def verify(window, template, snapshot, dest):
    """Keep partial receipts. Never pass uncompleted windows into statistics."""
    if window not in WINDOWS[1:]:
        raise ValueError("Use verify_w1_followup.py for the W1 pilot and its two follow-up seeds")
    template, snapshot, dest = (p.resolve() for p in (template, snapshot, dest))
    done = extract(window, snapshot, template, dest)
    if set(scope(window)) != done:
        print(f"PENDING: {window} has {len(done)} / {len(scope(window))} units. No final report.")
        return False
    # An earlier partial snapshot cannot turn a later incomplete run into a result.
    # 'done' above must be complete in this snapshot, including embedded receipts.
    index = dest / "batch_index.json"
    rows = [dict(window=window, function_seed=s, folder=f"f{s}",
                 notebook=Path(os.path.relpath(template, dest)).as_posix()) for s in FUNCTION_SEEDS]
    stash(index, payload(rows))
    root, tag = dest / "analysis_input", window.lower()
    units, members = assemble(index, root, tag)
    assembly = json.loads((root / "assembly.json").read_bytes())
    if units != 28 or {m["bundle_sha256"] for m in assembly["completed"].values()} != {BUNDLE_ID}:
        raise ValueError("Window has a different package or incorrect number of units")
    folder = analyze(root, root, tag)
    ledger = read_table(folder / "units.csv")
    pairs = read_table(folder / "paired_differences.csv")
    if (len(ledger) != 76 or len({r["fingerprint"] for r in ledger}) != 76
            or {r["window"] for r in ledger} != {window}
            or len(pairs) != 99 or sum(r["contrast"] == "end_to_end_pbir_minus_gift" for r in pairs) != 9):
        raise ValueError("Incomplete or mixed report")
    block = intervals(root, tag)
    if len(block["verified_result_sha256"]) != 72:
        raise ValueError("Incomplete paired paths")
    stash(folder / "paired_date_block_intervals.json", payload(block))
    stash(folder / "intake.json", payload(dict(
        window=window, units=units, members=members, paired_paths=72, matched_ppo=3,
        equal_weight=1, traditional=8, snapshot_sha256=sha(snapshot.read_bytes()),
        template_sha256=sha(template.read_bytes()), bundle_sha256=BUNDLE_ID,
        assembly_sha256=sha((root / "assembly.json").read_bytes()))))
    print("VERIFIED", window, folder)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--window", required=True, choices=WINDOWS[1:])
    p.add_argument("--template", required=True, type=Path)
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--extract", required=True, type=Path)
    p.add_argument("--require-complete", action="store_true")
    args = p.parse_args()
    if not verify(args.window, args.template, args.snapshot, args.extract) and args.require_complete:
        sys.exit(2)
