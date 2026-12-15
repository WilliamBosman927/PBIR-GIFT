"""Build, preflight, extract or resume the frozen manual-potential control on six-stock panels."""
import argparse
import ast
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from build_revision_colab import literal, make_cell, notebook_assignments, prior_bundle
from extract_colab_checkpoints import checkpoints, remember
from manual_holdout_session import LEAVES, OLD_BUNDLE, read_pair, tree, verified_archive
from revision_checkpoints import archive, digest, merge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ORIGINAL = ROOT/"output/PBIR_Revision_T4.ipynb"
DEFAULT = ROOT/"output/PBIR_Manual_Potential_T4_20261210.ipynb"


def unpack(payload):
    with ZipFile(io.BytesIO(payload)) as z:
        names = z.namelist()
        if len(set(names)) != len(names) or any(
            Path(n).is_absolute() or ".." in Path(n).parts or "\\" in n or ":" in n for n in names):
            raise ValueError("Invalid embedded package members")
        return {n:z.read(n) for n in names}


def extension(plan):
    from summarize_revision_holdout import summarize
    run = ROOT/"results/revision_20261204/colab_holdout_complete"
    formal = run/"holdout/formal"
    if summarize(formal,"Tesla T4") != json.loads((run/"holdout_paired_readout.json").read_bytes()):
        raise ValueError("The original generated baselines failed source verification")
    files = {"manual_holdout_session.py":Path(__file__).with_name("manual_holdout_session.py").read_bytes(),
             "old-runtime.json":(run/"runtime.json").read_bytes(),
             "parent.sha256":OLD_BUNDLE.encode()}
    for unit in plan:
        relative = tree(*unit, "generated")
        for leaf in LEAVES:
            files[(Path("baseline")/relative/leaf).as_posix()] = (formal/unit[-1]/relative/leaf).read_bytes()
    return archive(files)


def load_outputs(inputs, plan, identity):
    batches, restored = {}, {}
    runtime = None
    for path in inputs:
        if path.suffix.lower() == ".ipynb":
            nodes = notebook_assignments(path)
            if ast.literal_eval(nodes["STUDY_SHA"]) != identity:
                raise ValueError("Output notebook belongs to another manual study")
            inherited = []
            for expected, text in ast.literal_eval(nodes["RESTORE"]):
                data = base64.b64decode(text, validate=True)
                if digest(data) != expected:
                    raise ValueError("Inherited checkpoint hash mismatch")
                inherited.append((None,data))
            cells = json.loads(path.read_bytes())["cells"]
            if any("PBIR_CHECKPOINT_V1 " in "".join(o.get("text", [])) for c in cells for o in c.get("outputs",[])):
                inherited.extend(checkpoints(path))
        else:
            inherited = [(None, path.read_bytes())]
        for record, payload in inherited:
            with ZipFile(io.BytesIO(payload)) as z:
                meta, members = verified_archive(z, plan, identity)
                index = meta["batch"]
                filename = f"PBIR_T4_manual_holdout_{index:03}.zip"
                if record is not None and (record["name"] != filename or record["runs"] != 2):
                    raise ValueError("Notebook checkpoint marker differs from the archive")
                if runtime is not None and meta["runtime"] != runtime:
                    raise ValueError("Cannot combine batches produced on different runtimes")
                runtime = meta["runtime"]
                remember(batches, index, payload)
                for n in members:
                    remember(restored, n, z.read(n))
    return batches, restored, runtime


SETUP = '''
import base64, hashlib, io, os, sys
from pathlib import Path
from zipfile import ZipFile
def decode(payload, sha):
    data = base64.b64decode(payload, validate=True)
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Embedded package hash mismatch")
    return data
def deploy(data, folder):
    folder.mkdir(exist_ok=True, parents=True)
    with ZipFile(io.BytesIO(data)) as z:
        for n in z.namelist():
            dst = (folder/n).resolve()
            if not dst.is_relative_to(folder) or dst == folder:
                raise ValueError("Invalid package path")
            content = z.read(n)
            if dst.exists() and dst.read_bytes() != content:
                raise ValueError(f"Conflicting package file {n}")
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(content)
project = Path("/content") / ("pbir-revision-"+BUNDLE_SHA[:16]) / "project"
study = Path("/content") / ("pbir-manual-"+STUDY_SHA[:16])
deploy(decode(BUNDLE, BUNDLE_SHA), project)
deploy(decode(STUDY, STUDY_SHA), study)
sys.path[:0] = [str(study), str(project), str(project/"scripts")]
os.environ.update(GIFT_TORCH_DEVICE="cuda", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.modules.pop("manual_holdout_session", None)
from manual_holdout_session import Session
session = Session(project, study, STUDY_SHA, [decode(v,h) for h,v in RESTORE])
'''


def build(bundle, study, batches, plan, dest):
    instructions = ("# 六股外测 · 人工势函数对照\n每格是一组匹配的 PBIR 策略，两组六股、两个冻结函数来源、三个 PPO 种子，共 12 对。"
                    "只改变评分来源，固定训练预算 50 回合。此扩展在六股初始结果揭盲之后执行，测试集已使用。"
                    "运行完一格即可保存带输出的笔记本或下载该格 ZIP。若需要同步到已经挂载的私人 Drive 目录，"
                    "可在训练前将环境变量 PBIR_PRIVATE_OUTPUT_DIR 指向该目录。默认使用当前云端运行时存储并输出下载链接。"
                    "导出的训练日志只显示单格回执。完成 12 对之后再解释总体。")
    setup = ("#@title 初始化冻结程序、基线回执和 T4\nBUNDLE_SHA = "+repr(digest(bundle))+
             "\nBUNDLE = "+literal(bundle)+"\nSTUDY_SHA = "+repr(digest(study))+"\nSTUDY = "+literal(study)+
             "\nRESTORE = [\n"+"".join("("+repr(digest(data))+", "+literal(data)+"),\n"
                                        for _,data in sorted(batches.items()))+"]\n"+SETUP)
    cells = [make_cell("markdown","instructions",instructions),make_cell("code","setup",setup)]
    for i, unit in enumerate(plan,1):
        if i not in batches:
            title = f"第 {i}/12 对 · {unit[-1]} · {unit[2]} · PPO {unit[3]}"
            cells.append(make_cell("code",f"pair-{i}",f"#@title {title}\nsession.run({i})\n"))
    cells.append(make_cell("code","report","#@title 核验 12 对并显示总体\nsession.report()\n"))
    nb = dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={
        "accelerator":"GPU","colab":{"gpuType":"T4","name":dest.name,"provenance":[]},
        "kernelspec":{"name":"python3","display_name":"Python 3"}})
    content=json.dumps(nb,ensure_ascii=False,indent=1).encode()
    if dest.exists() and dest.read_bytes() != content:
        raise ValueError("Choose a new notebook filename; the destination already has different content")
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(content)
    print(f"Notebook {dest}, SHA256 {digest(content)}, extension {digest(study)}, pairs={len(plan)}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-notebook",type=Path,help="Use the exact manual extension already deployed")
    p.add_argument("--resume",type=Path,nargs="+",default=[])
    p.add_argument("--extract",type=Path,help="New directory for restored results")
    p.add_argument("--output",type=Path)
    p.add_argument("--preflight",action="store_true",help="Perform 24 dry-runs against the frozen package")
    a=p.parse_args()
    bundle=prior_bundle(a.from_notebook or ORIGINAL)
    if digest(bundle)!=OLD_BUNDLE:
        raise ValueError("Unexpected source package")
    project_files=unpack(bundle)
    plan=json.loads(project_files["revision_plan.json"])["holdout"]
    if len(plan)!=12:
        raise ValueError("Expected original 12-unit holdout plan")
    if a.from_notebook:
        assignments=notebook_assignments(a.from_notebook)
        study=base64.b64decode(ast.literal_eval(assignments["STUDY"]),validate=True)
        if digest(study)!=ast.literal_eval(assignments["STUDY_SHA"]):
            raise ValueError("Unexpected extension package hash")
    else:
        study=extension(plan)
    batches,files,runtime=load_outputs(a.resume,plan,digest(study))
    if a.extract:
        if a.extract.exists() or not files:
            p.error("--extract needs a new destination and verified batches")
        a.extract.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=a.extract.parent) as temp:
            stage=Path(temp)/"results"
            merge(files,stage)
            merge({"runtime.json":json.dumps(runtime,sort_keys=True).encode()},stage)
            for i in batches:
                read_pair(stage,plan[i-1],runtime)
            stage.rename(a.extract)
        print(f"Extracted and verified {len(batches)} / 12 matched pairs")
    if a.preflight:
        with tempfile.TemporaryDirectory() as temp:
            project,extra=Path(temp)/"project",Path(temp)/"study"
            merge(project_files,project)
            merge(unpack(study),extra)
            subprocess.run([sys.executable,str(extra/"manual_holdout_session.py"),str(project),str(extra),"check"],
                           cwd=project,check=True)
    if a.output or not a.extract:
        build(bundle,study,batches,plan,a.output or DEFAULT)


if __name__=="__main__":
    main()
