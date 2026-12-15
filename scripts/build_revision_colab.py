"""Build a self-contained private revision notebook, or verify and recover its checkpoints."""

import argparse
import ast
import base64
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import textwrap
from zipfile import ZipFile

from extract_colab_checkpoints import checkpoints, remember
from revision_checkpoints import archive, digest, export_name, merge, verify

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NAMES = {"all": "PBIR_Revision_T4", "sensitivity": "PBIR_Revision_Sensitivity",
         "holdout": "PBIR_Revision_Holdout"}
ARCHIVES = {"runtime": "243437e6b4c522556ccb12eca44f7d0bd7f7ef41c3d6f3b3d4aea510cb5c16a2",
            "inputs": "5f077f7802d7ae8cd1a410719dc46ff436902c971cdc46e634326226c90425e2"}
REFERENCE = {"torch": "2.14.1+cu130", "numpy": "2.4.6", "pandas": "2.2.3",
             "scipy": "1.16.3", "PyYAML": "6.0.3", "matplotlib": "3.10.0",
             "openai": "2.54.0", "shap": "0.54.1"}


def read_base(kind):
    payload = (ROOT / "output" / f"PBIR_colab_{kind}.zip").read_bytes()
    if digest(payload) != ARCHIVES[kind]:
        raise ValueError(f"Unexpected {kind} archive")
    return ZipFile(io.BytesIO(payload))


def build_bundle(study):
    import yaml
    from run_revision_experiments import batches

    studies = ("sensitivity", "holdout") if study == "all" else (study,)
    plan = {s: list(batches(s)) for s in studies}
    with read_base("runtime") as z:
        files = {name.removeprefix("PBIR-GIFT/"): z.read(name) for name in z.namelist()
                 if not name.endswith(("run_experiment_suite.py", "requirements.txt"))}
    current = ["portfolio_env.py", "gift_controller.py", "portfolio_features.py", "reward_rules.py",
               "run_reward_mechanism.py", "analyze_reward_mechanism.py", "split_adjustment.py",
               "run_revision_experiments.py", "scripts/revision_checkpoints.py", "scripts/revision_colab_session.py"]
    if "sensitivity" in plan:
        current.append("configs/actions/finsaber_historical_splits.json")
    if "holdout" in plan:
        current.extend(["configs/revision/holdout_A.yaml", "configs/revision/holdout_B.yaml",
                        "configs/revision/holdout_universe.yaml", "data/revision/holdout_splits.json",
                        "data/revision/holdout_provenance.json", "data/revision/holdout_A.pkl",
                        "data/revision/holdout_B.pkl"])
        # Retain only the fields needed to audit ticker and date exclusions.
        for path in sorted([*ROOT.glob("config*demo.yaml"), *(ROOT / "configs/panels").glob("*.yaml")]):
            config = yaml.safe_load(path.read_bytes())
            fields = {"data": {"tickers": config["data"]["tickers"]}, "experiment": {
                k: v for k, v in config["experiment"].items() if k.endswith("_period")}}
            files[path.relative_to(ROOT).as_posix()] = yaml.safe_dump(fields).encode()
    for name in current:
        files[name] = (ROOT / name).read_bytes()
    needed = {"evidence/stage_a_tuning/selection/selected_ppo.yaml", "data/NOTICE"}
    for s, units in plan.items():
        for panel, window, source, _, _ in units:
            if s == "sensitivity":
                needed.add(f"data/{panel}.pkl")
            for leaf in ("code.py", "shared_artifact.json", "reward_config.json"):
                needed.add(f"evidence/mechanism_sources/{panel}/{window}/seed_42/{source}/{leaf}")
    with read_base("inputs") as z:
        files.update({name: z.read("PBIR-GIFT/" + name) for name in needed})
    files["revision_plan.json"] = json.dumps(plan, sort_keys=True).encode()
    files["reference_packages.json"] = json.dumps(REFERENCE, sort_keys=True).encode()
    for name, payload in files.items():
        if not name.endswith(".pkl") and re.search(rb"sk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY", payload):
            raise ValueError(f"Unexpected credential-like content in {name}")
    return archive(files)


def notebook_assignments(path):
    nb = json.loads(path.read_text(encoding="utf-8-sig"))
    lines = "".join(nb["cells"][1]["source"])
    return {a.targets[0].id: a.value for a in ast.parse(lines).body if isinstance(a, ast.Assign)
            and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name)}


def prior_bundle(path):
    nodes = notebook_assignments(path)
    bundle = base64.b64decode(ast.literal_eval(nodes["BUNDLE"]), validate=True)
    if digest(bundle) != ast.literal_eval(nodes["BUNDLE_SHA"]):
        raise ValueError("Original notebook package hash mismatch")
    return bundle


def notebook_archives(path):
    nb = json.loads(path.read_text(encoding="utf-8-sig"))
    restored = ast.literal_eval(notebook_assignments(path)["RESTORE"])
    for wanted, encoded in restored:
        payload = base64.b64decode(encoded, validate=True)
        if digest(payload) != wanted:
            raise ValueError("Invalid inherited checkpoint checksum")
        yield None, payload
    outputs = [o for c in nb["cells"] for o in c.get("outputs", [])]
    marked = any("PBIR_CHECKPOINT_V1 " in "".join(o.get("text", [])) or
                 "PBIR_T4_revision_" in "".join(o.get("data", {}).get("text/html", [])) for o in outputs)
    if marked or not restored:
        yield from checkpoints(path)


def recover(paths, plan, sha):
    archives, files = {}, {}
    runtime = None
    for path in paths:
        inputs = notebook_archives(path) if path.suffix.lower() == ".ipynb" else [(None, path.read_bytes())]
        for record, payload in inputs:
            meta, restored = verify(payload, plan, sha)
            name = export_name(meta["study"], meta["batch"])
            if record is not None and (record["name"] != name or record["runs"] != (0 if meta["batch"] == "report" else 4)):
                raise ValueError(f"Conflicting revision output marker {name}")
            if runtime is not None and meta["runtime"] != runtime:
                raise ValueError("Cannot combine checkpoints from different runtime environments")
            runtime = meta["runtime"]
            remember(archives, name, payload)
            for n, v in restored.items():
                remember(files, n, v)
    if runtime is not None:
        files["runtime.json"] = json.dumps(runtime, sort_keys=True).encode()
    return archives, files


def literal(payload):
    return "(\n" + "\n".join(repr(s) for s in textwrap.wrap(base64.b64encode(payload).decode(), 160)) + "\n)"


SETUP = '''
import base64, hashlib, io, sys
from pathlib import Path
from zipfile import ZipFile
def unpack(text, wanted):
    data = base64.b64decode(text, validate=True)
    if hashlib.sha256(data).hexdigest() != wanted:
        raise ValueError("Embedded ZIP failed SHA-256 verification")
    return data
project = Path("/content") / ("pbir-revision-" + BUNDLE_SHA[:16]) / "project"
project.mkdir(parents=True, exist_ok=True)
with ZipFile(io.BytesIO(unpack(BUNDLE, BUNDLE_SHA))) as z:
    for name in z.namelist():
        target = (project / name).resolve()
        if not target.is_relative_to(project) or target == project:
            raise ValueError("Invalid package path")
        target.parent.mkdir(parents=True, exist_ok=True)
        data = z.read(name)
        if target.is_file() and target.read_bytes() != data:
            raise ValueError(f"Project file changed: {name}")
        if not target.is_file():
            target.write_bytes(data)
sys.path.insert(0, str(project / "scripts"))
for module in ("revision_checkpoints", "revision_colab_session"):
    sys.modules.pop(module, None)
from revision_colab_session import Session
session = Session(project, BUNDLE_SHA, [unpack(value, sha) for sha, value in RESTORE])
'''


def make_cell(kind, label, source):
    cell = {"cell_type": kind, "id": label, "metadata": {}, "source": source.splitlines(True)}
    if kind == "code":
        compile(source, label, "exec")
        cell.update(execution_count=None, outputs=[])
        cell["metadata"]["cellView"] = "form"
    return cell


def notebook(study, plan, bundle, archives, pending_only=False, single_cell=False):
    info = ("# PBIR-GIFT 修订实验 · T4\n每批使用同一冻结函数和 PPO 种子运行四个奖励对照，每臂训练 50 轮。"
            "初始化后可运行指定批次，或按顺序运行全部单元。每批完成后，请保留带输出的私有笔记本或下载对应 ZIP。"
            "若运行时被回收，可用仓库的 scripts/build_revision_colab.py、原笔记本及已保存输出恢复。\n")
    if pending_only:
        info += f"\n本次续跑已内嵌 {len(archives)} 个校验通过的历史检查点。初始化会恢复回执，后续单元仅包含待完成批次和汇总。"
    elif study == "all":
        info += "\n运行顺序为一组历史原价与拆股修正配对、两组新六股组合及其汇总、余下历史配对及汇总。"
    setup = ("#@title 初始化 T4、核验私有输入及恢复批次\nBUNDLE_SHA = " + repr(digest(bundle)) +
             "\nBUNDLE = " + literal(bundle) + "\nRESTORE = [\n" + "".join(
                 "(" + repr(digest(p)) + ", " + literal(p) + "),\n" for _, p in sorted(archives.items())) + "]\n" + SETUP)
    cells = [make_cell("markdown", "instructions", info), make_cell("code", "setup", setup)]
    schedule = {s: [(s, n) for n in range(1, len(units) + 1)] + [(s, "report")] for s, units in plan.items()}
    order = (schedule["sensitivity"][:2] + schedule["holdout"] + schedule["sensitivity"][2:]
             if study == "all" else schedule[study])
    if pending_only:
        order = [(s, n) for s, n in order if export_name(s, n) not in archives]
    if single_cell and order:
        schedule_literal = "\n".join(f"    ({s!r}, {n!r})," for s, n in order)
        cells.append(make_cell(
            "code", "run-queue",
            "#@title 连续运行剩余批次与汇总，每批输出一个可下载检查点\n"
            f"schedule = [\n{schedule_literal}\n]\n"
            "for study_name, batch in schedule:\n"
            "    session.run(study_name, batch)\n",
        ))
    for s, n in ([] if single_cell else order):
        if n == "report":
            title = f"核验全部训练与汇总 {s}"
        else:
            panel, window, source, seed, condition = plan[s][n - 1]
            title = f"{s} {n}/{len(plan[s])} · {panel} {window} · {source} · PPO {seed} · {condition}"
        cells.append(make_cell("code", f"{s}-{n}", f"#@title {title}\nsession.run({s!r}, {n!r})\n"))
    return dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        accelerator="GPU", colab=dict(gpuType="T4", name=NAMES[study] + ".ipynb", provenance=[]),
        kernelspec=dict(display_name="Python 3", language="python", name="python3")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=NAMES, default="all")
    p.add_argument("--from-notebook", type=Path, help="Use the exact private package from the original notebook")
    p.add_argument("--resume", nargs="+", type=Path, default=[], help="Saved notebooks with outputs or downloaded batch ZIPs")
    p.add_argument("--extract", type=Path, help="Verify and extract the original result tree into a new directory")
    p.add_argument("--pending-only", action="store_true", help="Emit cells only for batches or reports still missing")
    p.add_argument("--single-cell", action="store_true", help="Execute the ordered schedule in one kernel cell")
    p.add_argument("--output", type=Path, help="Write the new or resumed private notebook here")
    a = p.parse_args()
    bundle = prior_bundle(a.from_notebook) if a.from_notebook else build_bundle(a.study)
    with ZipFile(io.BytesIO(bundle)) as z:
        plan = json.loads(z.read("revision_plan.json"))
    if set(plan) != ({"holdout", "sensitivity"} if a.study == "all" else {a.study}):
        p.error("--study must match the original notebook")
    archives, files = recover(a.resume, plan, digest(bundle))
    if a.extract:
        if not files or a.extract.exists() or a.extract.is_symlink():
            p.error("--extract requires saved results and a new destination")
        a.extract.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=a.extract.parent) as tmp:
            stage = Path(tmp) / "results"
            merge(files, stage)
            stage.rename(a.extract)
        print(f"Verified and restored {len(archives)} checkpoint archives to {a.extract}")
        if not a.output:
            return
    dest = a.output or ROOT / "output" / (NAMES[a.study] + ("_Resumed" if archives else "") + ".ipynb")
    result = notebook(a.study, plan, bundle, archives, a.pending_only, a.single_cell)
    result["metadata"]["colab"]["name"] = dest.name
    data = json.dumps(result, ensure_ascii=False, indent=1).encode()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    print(f"{dest} {len(data)} bytes SHA256={digest(data)} bundle={digest(bundle)} cells={len(result['cells'])}")


if __name__ == "__main__":
    main()
