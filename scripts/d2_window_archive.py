"""Create or check one private, portable evidence archive. No model execution.

The archive contains generated functions and their responses. Keep it in the
private project. Only final receipts are included. Intermediate progress exports
remain in the original directories. Source releases use a separate allowlist.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from build_d2_colab import checkpoint, guard_file, members, sha, stash
from assemble_d2_batches import expected_units
from scripts.d2_study import PLAN, prepared
from scripts.d2_window_stats import benchmarks, require_interval_inputs, verified_panel
from scripts.revision_checkpoints import archive

MANIFEST = "EVIDENCE_SHA256.json"
REPORTS = ("units.csv", "paired_differences.csv", "paired_date_block_intervals.json",
           "validation_points.csv", "training_diagnostics.csv", "paired_diagnostics.csv",
           "fixed_path_costs.csv", "fixed_path_differences.csv", "within_function_seed_sd.csv",
           "window_means.csv", "equal_window_means.csv")
READOUT = ("summary.json", "stats-appendix.md", "figure-catalog.md", "cash-check.json", "cash-check.md",
           *(f"figures/{f}.{ext}" for f in ("paired","by_source","validation") for ext in ("png","pdf")))


def payload(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()


def pack(items):
    if MANIFEST in items:
        raise ValueError("Reserved manifest name")
    for n,data in items.items():
        guard_file(n,data)
    hashes = {n:sha(data) for n,data in items.items()}
    return archive({**items, MANIFEST:payload(hashes)})


def unpack(blob):
    items = members(blob)
    expected = json.loads(items.pop(MANIFEST))
    if expected != {n:sha(data) for n,data in items.items()}:
        raise ValueError("Evidence inventory mismatch")
    return items


def completed_receipts(folder, assembly):
    """Read only receipts named by the verified assembly, without a filename heuristic."""
    entries = json.loads((folder/"batch_index.json").read_bytes())
    lookup = {v["receipt_sha256"]:name for name,v in assembly["completed"].items()}
    if len(lookup) != len(assembly["completed"]):
        raise ValueError("Repeated unit receipt")
    found = {}
    for entry in entries:
        at = (folder/entry["folder"]/"runs"/"receipts").resolve()
        if not at.is_relative_to((ROOT/"results").resolve()):
            raise ValueError("Unexpected private receipt location")
        for file in at.glob("*.zip"):
            if file.is_symlink() or file.resolve().parent != at:
                raise ValueError("Unexpected receipt file")
            raw = file.read_bytes()
            name = lookup.get(sha(raw))
            if name is None:
                continue
            key = "receipts/"+name+".zip"
            if key in found:
                raise ValueError("Duplicate final checkpoint")
            found[key] = raw
    if len(found)!=len(lookup):
        raise ValueError("Missing final checkpoints")
    return found


def verify(blob, window):
    items = unpack(blob)
    tag = window.lower()
    plan = json.loads(PLAN.read_bytes())
    spec = prepared(window)
    if items["protocol/d2_study_v1.json"] != PLAN.read_bytes():
        raise ValueError("Changed study protocol")
    at = "analysis_input/"
    assembly = json.loads(items[at+"assembly.json"])
    if assembly["scope"] != tag or set(assembly["completed"]) != expected_units(plan,tag):
        raise ValueError("Incomplete study window")
    files, receipts = {}, set()
    for name,row in assembly["completed"].items():
        key = "receipts/"+name+".zip"
        raw = items[key]
        if sha(raw) != row["receipt_sha256"] or row["study_fingerprint"] != spec["fingerprint"]:
            raise ValueError("Receipt identity differs")
        meta, leaves = checkpoint(raw,row["bundle_sha256"])
        if not meta["complete"] or meta["label"] != name or meta["runtime"] != assembly["runtime"]:
            raise ValueError("Incorrect final receipt")
        receipts.add(key)
        for n,v in leaves.items():
            if files.setdefault(n,v) != v:
                raise ValueError("Inconsistent shared input")
    if {k for k in items if k.startswith("receipts/")} != receipts:
        raise ValueError("Unexpected receipt")
    if {n:sha(v) for n,v in files.items()} != assembly["member_sha256"]:
        raise ValueError("Final receipts do not cover the full assembly")
    if any(items[at+n] != data for n,data in files.items()):
        raise ValueError("Extracted and archived evidence differ")
    reports = f"analysis_input/reports/{tag}/"
    if any(reports+n not in items for n in REPORTS) or any("readout/"+n not in items for n in READOUT):
        raise ValueError("Incomplete offline readout")
    interval = json.loads(items[reports+"paired_date_block_intervals.json"])
    require_interval_inputs(assembly,interval,window,plan["analysis"])
    for n in ("summary.json","cash-check.json"):
        record = json.loads(items["readout/"+n])
        if record["assembly_sha256"] != sha(items[at+"assembly.json"]) or record["window"] != window:
            raise ValueError("Readout refers to another assembly")
    return dict(window=window, completed=len(receipts), evidence_files=len(files),
                archive_files=len(items)+1, size=len(blob), sha256=sha(blob))


def make(folder, window, brief=None):
    root = folder/"analysis_input"
    tag = window.lower()
    info, _, _, _, spec = verified_panel(root,window)
    if len(benchmarks(root,spec,info["runtime"]))!=8:
        raise ValueError("Missing traditional baseline")
    assembly = json.loads((root/"assembly.json").read_bytes())
    take = completed_receipts(folder,assembly)
    take["protocol/d2_study_v1.json"] = PLAN.read_bytes()
    for name in ("assembly.json", *assembly["member_sha256"]):
        take["analysis_input/"+name] = (root/name).read_bytes()
    report = f"analysis_input/reports/{tag}/"
    for name in REPORTS:
        take[report+name] = (folder/report/name).read_bytes()
    for name in ("intake.json","d1_d2_design_w1.json"):
        if (folder/report/name).is_file():
            take[report+name] = (folder/report/name).read_bytes()
    for name in READOUT:
        take["readout/"+name] = (folder/"readout"/name).read_bytes()
    # Keep source references readable after extraction outside the repository.
    take["readout/cash-check.md"] = take["readout/cash-check.md"].replace(
        "[复算程序](../../../scripts/d2_cash_replay.py)".encode(),
        "复算程序见项目中的 `scripts/d2_cash_replay.py`".encode())
    note = folder/"readout/analysis-report.md"
    if note.is_file():
        text = note.read_text(encoding="utf-8")
        # The working log with cloud notebook links is deliberately omitted.
        text = text.replace("[验收记录](../../d2_intake_20261214/运行与验收.md)",
                            "[归档清单](../EVIDENCE_SHA256.json)")
        take["readout/analysis-report.md"] = text.encode()
    if brief:
        pdf = brief.read_bytes()
        if not pdf.startswith(b"%PDF-") or brief.suffix.lower() != ".pdf" or window not in brief.name:
            raise ValueError("Unexpected briefing")
        take["readout/"+brief.name] = pdf
    take["README.md"] = f"""# PBIR-GIFT D2 {window} 私有验收归档

本包保存原始终版回执、解出的研究记录、逐日复算和统计附录。含生成代码、模型响应及私有研究记录。请保留在非共享目录内。
每窗共 28 个完整单元，含 6 份入选函数、72 条四臂训练、3 条同预算 PPO、等权以及 8 条独立传统策略和 XGBoost 记录。不要把压缩回执和对应解出文件算作两组观察。
先读 readout 中的报告与统计附录，再用 analysis_input/reports/{tag} 中的表核对。终版回执位于 receipts。EVIDENCE_SHA256.json 记录其余成员的摘要。
原始行情、临时进度、可执行笔记本与项目源码单独保存。请用项目内 scripts/d2_window_archive.py 的 --check 选项验收。复算需保留原项目数据路径和版本。无需运行任何生成的代码。
""".encode()
    raw = pack(take)
    return raw, verify(raw,window)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--window", required=True, choices=[f"W{i}" for i in range(1,7)])
    p.add_argument("--brief", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path)
    mode.add_argument("--folder", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.check:
        print(json.dumps(verify(a.check.read_bytes(),a.window)))
    else:
        if not a.output or not a.output.name.startswith("PBIR_D2_"+a.window+"_verified_") or a.output.suffix!=".zip":
            p.error("Use a PBIR_D2_Wn_verified_*.zip private destination")
        raw, proof = make(a.folder.resolve(),a.window,a.brief)
        stash(a.output,raw)
        if verify(a.output.read_bytes(),a.window)!=proof:
            raise ValueError("Evidence changed after write")
        print(json.dumps(proof))
