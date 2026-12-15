"""Reproduce the retrospective sector-matched D2 stock replacement without prices."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/revision/historical_disjoint_selection_v1.json"
OUT = ROOT / "configs/revision/historical_disjoint_panel_v1.json"


def select(plan):
    pool = set(plan["djia"])
    d1, old = plan["d1"], plan["old_d2"]
    overlap = set(d1) & set(old)
    strata = plan["djia_by_target_sector"]
    if (len(pool) != 30 or len(plan["djia"]) != 30 or len(set(d1)) != len(d1)
            or len(set(old)) != len(old) or len(d1) != 5 or len(old) != 5
            or set(plan["replacement_strata"]) != overlap
            or any(not set(x) <= pool or len(set(x)) != len(x) for x in strata.values())):
        raise ValueError("Invalid source roster, development panel, or strata")
    panel, audit = [], []
    for ticker in old:
        if ticker not in overlap:
            panel.append(ticker)
            continue
        sector = plan["replacement_strata"][ticker]
        eligible = set(strata[sector]) - set(d1) - set(old) - set(panel)
        rank = sorted((hashlib.sha256(t.encode("ascii")).hexdigest(), t) for t in eligible)
        if not rank:
            raise ValueError(f"No eligible stock in {sector}")
        panel.append(rank[0][1])
        audit.append(dict(outgoing=ticker, sector=sector, selected=panel[-1],
                          ranking=[dict(ticker=t, sha256=h) for h, t in rank]))
    if len(set(panel)) != len(old) or set(d1).intersection(panel):
        raise ValueError("Invalid panel membership")
    return dict(id=plan["id"], d1=d1, old_d2=old, new_d2=panel,
                overlap_before=sorted(overlap), overlap_after=[], replacements=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    receipt = {**select(json.loads(raw)), "selection_plan_sha256": hashlib.sha256(raw).hexdigest()}
    data = (json.dumps(receipt, indent=2) + "\n").encode()
    if args.output.exists():
        if data != args.output.read_bytes():
            raise ValueError(f"Existing receipt differs: {args.output}")
    else:
        with args.output.open("xb") as out:
            out.write(data)
    print("D1 =", ",".join(receipt["d1"]), "| D2 new =", ",".join(receipt["new_d2"]))


if __name__ == "__main__":
    main()
