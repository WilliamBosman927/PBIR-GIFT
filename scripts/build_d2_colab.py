"""Package, resume and extract one frozen D2 window and function seed per private notebook."""
import argparse
import ast
import base64
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple("""
scripts/d2_study.py scripts/d2_evaluate.py scripts/d2_generate.py scripts/build_d2_colab.py
scripts/d2_traditional.py config_traditional_baselines.yaml
scripts/revision_checkpoints.py gift_controller.py ppo_agent.py portfolio_env.py
portfolio_features.py feature_library.py code_sandbox.py market_stats.py regime_detector.py
ic_analyzer.py learning_curve.py metrics.py prompts.py prompts_PRIR.py reward_rules.py
split_adjustment.py manual_potential.py run_reward_mechanism.py supplemental_experiment_utils.py
final_paired_runner.py hparam_sweep_runner.py final_pair_visualization.py full_method_visualization.py
hparam_visualization.py analyze_reward_mechanism.py traditional_baselines.py
""".split())
INPUTS = ("configs/revision/d2_study_v1.json", *(
    "data/revision/historical_disjoint_v1/" + n for n in ("portfolio_historical_d2.pkl", "splits.json", "provenance.json")))
SETS = ("pure_gift", "pbir")
SEEDS = (11, 29, 47)
ARMS = ("zero", "direct", "matched_direct", "pbir")
WINDOWS = tuple(f"W{i}" for i in range(1,7))
FUNCTION_SEEDS = (42,123,456)
BATCH_SCHEMA = 2
META = "d2_checkpoint.json"
LEAVES = ("completed.json","result.json","resolved_config.yaml","learning_curve.json")
SECRET = re.compile(rb"sk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY|Bearer [A-Za-z0-9._-]{20,}")
sha = lambda b: hashlib.sha256(b).hexdigest()


def guard_file(n, data):
    if (not n or n != str(PurePosixPath(n)) or n.startswith("/") or ":" in n or "\\" in n
            or ".." in PurePosixPath(n).parts or any(ord(c)<32 for c in n)):
        raise ValueError("Unsafe checkpoint or project member")
    if SECRET.search(data):
        raise ValueError(f"Credential-like content in {n}; file excluded")


def members(blob):
    with ZipFile(io.BytesIO(blob)) as z:
        if len(z.namelist()) != len(set(z.namelist())) or sum(a.file_size for a in z.infolist()) > 100_000_000:
            raise ValueError("Unacceptable archive size or duplicate names")
        items = {n:z.read(n) for n in z.namelist()}
    for n, data in items.items():
        guard_file(n, data)
    return items


def project_bundle():
    from revision_checkpoints import archive
    fs = {}
    for n in SOURCES + INPUTS:
        p = ROOT/n
        if p.is_symlink() or not p.resolve().is_relative_to(ROOT):
            raise ValueError(f"Unexpected input location {n}")
        fs[n] = p.read_bytes()
        guard_file(n,fs[n])
    return archive(fs)


def traditional_files(window):
    return tuple([f"{window}/traditional/{m}/deterministic.json"
                  for m in ("sma","wma","atr","bollinger","turn_of_month")]
                 +[f"{window}/traditional/xgboost/seed_{s}.json" for s in FUNCTION_SEEDS])


def batch_prefix(window, fseed):
    if window not in WINDOWS or fseed not in FUNCTION_SEEDS:
        raise ValueError("Unknown D2 window or function seed")
    # Preserve the original W1 launch labels, including all saved partial receipts.
    return "" if (window, fseed)==("W1",42) else f"{window}_f{fseed}__"


def labels(window="W1", fseed=42):
    prefix = batch_prefix(window, fseed)
    shared = [f"baseline_{s}" for s in SEEDS]+["traditional"] if fseed==42 else []
    paired = [k for source in SETS for k in [f"source_{source}",*[f"arms_{source}_{s}" for s in SEEDS]]]
    return [prefix+k for k in shared+paired]


def parse_label(label):
    match = re.fullmatch(r"(W[1-6])_f(42|123|456)__(.+)",label)
    window, fseed, unit = (match[1],int(match[2]),match[3]) if match else ("W1",42,label)
    if label not in labels(window, fseed):
        raise ValueError("Unknown D2 study unit")
    return window, fseed, unit


def export_prefix(label):
    window, fseed, _ = parse_label(label)
    return "PBIR_T4_d2_" if batch_prefix(window, fseed) else "PBIR_T4_d2_W1_"


def group(label):
    window, fseed, label = parse_label(label)
    if label=="traditional":
        return ["scripts/d2_traditional.py","--window",window], [f"{window}/traditional/"]
    if label.startswith("baseline_"):
        seed = int(label.split("_")[-1])
        return ["scripts/d2_evaluate.py","baseline","--window",window,"--seed",str(seed)], [
            f"{window}/baselines/ppo_{seed}/ppo_matched/",f"{window}/baselines/equal_weight/"]
    for source in SETS:
        if label == f"source_{source}":
            return ["scripts/d2_generate.py","--window",window,"--source",source,"--seed",str(fseed)], [
                f"generation/{window}/{source}/seed_{fseed}/"]
        for s in SEEDS:
            if label == f"arms_{source}_{s}":
                return ["scripts/d2_evaluate.py","four-arm","--window",window,"--source",source,
                        "--function-seed",str(fseed),"--seed",str(s)], [
                            f"{window}/paired/{source}/seed_{fseed}/ppo_{s}/{a}/" for a in ARMS]
    raise AssertionError(label)


def admissible(label, name):
    _, prefixes=group(label)
    window, _, label=parse_label(label)
    if label=="traditional":
        return name in traditional_files(window)
    if label.startswith("source_"):
        if not name.startswith(prefixes[0]):
            return False
        parts = PurePosixPath(name[len(prefixes[0]):])
        return (str(parts) in ("cell.json","selection.json","selected/manifest.json","selected/code.py","selected/reward_config.json")
                or re.fullmatch(r"round_\d+/(?:response_[1239]|train_[123]|invalid_(?:[123]|rules)|feedback|(?:failure|train_failure)_[1239]_[a-f0-9]{32})\.json",str(parts)) is not None)
    return any(name==p+leaf for p in prefixes for leaf in LEAVES)


def checkpoint(blob, identity):
    files = members(blob)
    meta = json.loads(files.pop(META))
    key = meta["label"]
    if (meta["schema"] != 1 or meta["bundle_sha256"] != identity or not files
            or any(not admissible(key,n) for n in files)
            or meta["hashes"] != {n:sha(v) for n,v in files.items()}):
        raise ValueError("Invalid D2 checkpoint membership, source or content")
    _, prefixes = group(key)
    window, _, key = parse_label(key)
    if key=="traditional":
        if not meta["complete"] or set(files)!=set(traditional_files(window)):
            raise ValueError("Incomplete traditional baseline group")
        for data in files.values():
            row=json.loads(data)
            if sha(json.dumps(row["record"],sort_keys=True,separators=(",",":"),allow_nan=False).encode())!=row["record_hash"]:
                raise ValueError("Invalid traditional record")
    elif key.startswith("source_"):
        if meta["complete"] and not all(prefixes[0]+"selected/"+n in files for n in ("code.py","manifest.json","reward_config.json")):
            raise ValueError("Missing selected function")
    else:
        if not meta["complete"] or set(files)!={p+leaf for p in prefixes for leaf in LEAVES}:
            raise ValueError("Incomplete baseline or reward group")
        for p in prefixes:
            receipt=json.loads(files[p+"completed.json"])
            if receipt["hashes"] != {n:sha(files[p+n]) for n in LEAVES if n!="completed.json"}:
                raise ValueError("Invalid inner run hashes")
    return meta, files


def stash(path, data):
    if path.is_symlink() or (path.exists() and path.read_bytes()!=data):
        raise ValueError("Conflicting existing file "+str(path))
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(path.name+".d2writing")
        tmp.write_bytes(data)
        tmp.replace(path)


def collect(inputs,identity):
    from build_revision_colab import notebook_assignments
    from extract_colab_checkpoints import checkpoints
    results={}
    for p in inputs:
        if p.suffix.lower()==".ipynb":
            nodes=notebook_assignments(p)
            if ast.literal_eval(nodes["BUNDLE_SHA"])!=identity:
                raise ValueError("Notebook comes from a different frozen deployment")
            pairs=ast.literal_eval(nodes["RESTORE"])
            items=[]
            for wanted, content in pairs:
                b=base64.b64decode(content,validate=True)
                if sha(b)!=wanted:
                    raise ValueError("Embedded recovery checksum mismatch")
                items.append(b)
            nb=json.loads(p.read_bytes())
            if any("PBIR_CHECKPOINT_V1 " in "".join(o.get("text",[])) for c in nb["cells"] for o in c.get("outputs",[])):
                items.extend(b for r,b in checkpoints(p))
        else:
            items=[p.read_bytes()]
        for b in items:
            checkpoint(b,identity)
            results[sha(b)]=b
    return list(results.values())


class Session:
    def __init__(self, project, identity, restored):
        import torch
        from importlib.metadata import version,PackageNotFoundError
        self.project=project
        self.identity=identity
        self.root=project.parent/"runs"
        self.done=set()
        self.partial={}
        self.secret_unavailable=False
        if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
            raise RuntimeError("This frozen study requires a Tesla T4")
        essential={"torch":None,"numpy":None,"pandas":None,"scipy":None,"PyYAML":"6.0.3",
                   "matplotlib":"3.10.0","shap":"0.54.1","openai":"2.54.0","xgboost":"3.1.2"}
        for n,v in essential.items():
            try:
                version(n)
            except PackageNotFoundError:
                if v is None:
                    raise RuntimeError("Missing Colab runtime dependency "+n)
                subprocess.run([sys.executable,"-m","pip","install","--quiet",f"{n}=={v}"],check=True)
        self.runtime={"gpu":torch.cuda.get_device_name(0),"python":platform.python_version(),
                      "packages":{n:version(n) for n in essential}}
        self.root.mkdir(parents=True,exist_ok=True)
        for b in restored:
            meta,files=checkpoint(b,self.identity)
            if meta["runtime"]!=self.runtime:
                raise ValueError("Runtime differs from supplied D2 checkpoints")
            for n,v in files.items():
                stash(self.root/n,v)
            if meta["complete"]:
                self.done.add(meta["label"])
        print("D2_RUNTIME", json.dumps(self.runtime),"bundle",identity,"restored",sorted(self.done),flush=True)

    def publish(self,label,complete,files):
        from revision_checkpoints import archive
        from IPython.display import HTML,display
        if not files:
            return
        _, _, unit = parse_label(label)
        if unit.startswith("source_"):
            # Only display allowlisted filenames. Provider output stays in the private receipts.
            changes = [PurePosixPath(n).relative_to(group(label)[1][0]).as_posix()
                       for n in sorted(files) if admissible(label, n)]
            print("D2_PROGRESS", label, "complete" if complete else "partial", *changes, flush=True)
        meta=dict(schema=1,label=label,complete=complete,bundle_sha256=self.identity,runtime=self.runtime,
                  hashes={n:sha(v) for n,v in files.items()})
        b=archive({**files,META:json.dumps(meta,sort_keys=True).encode()})
        checkpoint(b,self.identity)
        tag=label if complete else label+"_part_"+sha(b)[:16]
        name=f"{export_prefix(label)}{tag}.zip"
        stash(self.project.parent/"exports"/name,b)
        if "PBIR_D2_PRIVATE_DIR" in os.environ:
            home=Path("/content/drive/MyDrive").resolve()
            out=Path(os.environ["PBIR_D2_PRIVATE_DIR"]).resolve()
            if not home.is_dir() or not out.is_relative_to(home) or out==home:
                raise ValueError("Use a private subfolder of mounted MyDrive")
            stash(out/name,b)
        print("PBIR_CHECKPOINT_V1 "+json.dumps(dict(name=name,size=len(b),sha256=sha(b),chunk=tag,
            runs=(8 if unit=="traditional" else 4 if unit.startswith("arms_") else (1 if unit.startswith("baseline_") else 0)) if complete else 0)),flush=True)
        display(HTML(f'<a download="{name}" href="data:application/zip;base64,{base64.b64encode(b).decode()}">Download {name}</a>'))

    def gather(self,label):
        result={}
        for prefix in group(label)[1]:
            for p in sorted((self.root/prefix).rglob("*")):
                n=p.relative_to(self.root).as_posix()
                if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(self.root) and admissible(label,n):
                    data=p.read_bytes()
                    guard_file(n,data)
                    result[n]=data
        return result

    def run(self,label):
        if label in self.done:
            print("Already restored",label)
            return
        cmd,prefixes=group(label)
        window, fseed, unit = parse_label(label)
        source=unit.startswith("source_")
        if unit.startswith("arms_") and batch_prefix(window, fseed)+"source_"+cmd[cmd.index("--source")+1] not in self.done:
            print("D2_PENDING",label,"requires a verified selected source")
            return
        env={k:v for k,v in os.environ.items() if k not in ("DASHSCOPE_API_KEY","OPENAI_API_KEY","QWEN_API_KEY")}
        env.update(GIFT_TORCH_DEVICE="cuda",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",MPLBACKEND="Agg",
                   PYTHONUNBUFFERED="1",PYTHONPATH=str(self.project)+os.pathsep+str(self.project/"scripts"))
        if source:
            if self.secret_unavailable:
                print("D2_PENDING",label,"Colab Secret unavailable")
                return
            from google.colab import userdata
            try:
                key=userdata.get("DASHSCOPE_API_KEY")
            except userdata.TimeoutException:
                print("D2_PENDING", label, "Colab Secrets timed out before generation. Resume this cell from the attached UI.")
                return
            except (userdata.SecretNotFoundError,userdata.NotebookAccessError):
                key=None
            if not key:
                self.secret_unavailable=True
                print("D2_PENDING",label,"DASHSCOPE_API_KEY is absent or access is disabled in Colab Secrets")
                return
            env["DASHSCOPE_API_KEY"]=key
            del key
        print("D2_START",label,flush=True)
        # Child output is never streamed for API work. Neither prompts nor provider errors can leak a key to the notebook.
        proc=subprocess.Popen([sys.executable,*cmd,"--root" if source else "--results-root",str(self.root)],
             cwd=self.project,env=env,stdout=subprocess.DEVNULL if source else subprocess.PIPE,
             stderr=subprocess.DEVNULL if source else subprocess.STDOUT)
        env.pop("DASHSCOPE_API_KEY",None)
        if source:
            previously=set()
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=18)
                    except subprocess.TimeoutExpired:
                        pending={n:v for n,v in self.gather(label).items() if n not in previously}
                        if pending:
                            self.publish(label,False,pending)
                            previously.update(pending)
            except BaseException:
                proc.terminate()
                proc.wait()
                raise
        else:
            data, _=proc.communicate()
            if proc.returncode:
                msg=data.decode(errors="replace")[-1200:]
                if not SECRET.search(msg.encode()):
                    print(msg,flush=True)
        if proc.returncode:
            if source:
                remaining={n:v for n,v in self.gather(label).items() if n not in previously}
                self.publish(label,False,remaining)
            raise RuntimeError(f"D2 {label} exited {proc.returncode}; preserve existing checkpoints")
        self.publish(label,True,self.gather(label))
        self.done.add(label)


SETUP = '''
import base64, hashlib, io, sys
from pathlib import Path
from zipfile import ZipFile
def decode(text, wanted):
    b=base64.b64decode(text,validate=True)
    if hashlib.sha256(b).hexdigest()!=wanted: raise ValueError("Package checksum mismatch")
    return b
project=Path("/content")/("pbir-d2-"+BUNDLE_SHA[:16])/"project"
project.mkdir(parents=True,exist_ok=True)
with ZipFile(io.BytesIO(decode(BUNDLE,BUNDLE_SHA))) as z:
    for name in z.namelist():
        p=(project/name).resolve()
        if not p.is_relative_to(project) or p==project: raise ValueError("Invalid bundle path")
        data=z.read(name)
        if p.exists() and p.read_bytes()!=data: raise ValueError("Changed frozen source")
        if not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(data)
sys.path[:0]=[str(project/"scripts"),str(project)]
for module in ("build_d2_colab","revision_checkpoints"):
    sys.modules.pop(module,None)
from build_d2_colab import Session
session=Session(project,BUNDLE_SHA,[decode(v,h) for h,v in RESTORE])
'''


def main(argv=None):
    from build_revision_colab import literal,make_cell,prior_bundle
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("baseline","paired","w1","window"),default="baseline")
    p.add_argument("--window",choices=WINDOWS,default="W1")
    p.add_argument("--function-seed",type=int,choices=FUNCTION_SEEDS,default=42)
    p.add_argument("--output",type=Path)
    p.add_argument("--from-notebook",type=Path)
    p.add_argument("--resume",type=Path,nargs="+",default=[])
    p.add_argument("--extract",type=Path)
    args=p.parse_args(argv)
    batch = (args.window,args.function_seed)
    if args.stage=="w1" and batch!=("W1",42):
        p.error("Legacy --stage w1 is only for W1/42. Use --stage paired or window.")
    if args.stage=="baseline" and args.function_seed!=42 and not (args.extract and not args.output):
        p.error("Shared baselines belong to the seed 42 batch only.")
    source=prior_bundle(args.from_notebook) if args.from_notebook else project_bundle()
    fs=members(source)
    if set(fs)!=set(SOURCES+INPUTS):
        raise ValueError("Project archive differs from the public source and private data allowlist")
    identity=sha(source)
    recovered=collect(args.resume,identity)
    if args.output or not args.extract:
        if batch!=("W1",42) and b"BATCH_SCHEMA = 2" not in fs["scripts/build_d2_colab.py"]:
            p.error("The selected frozen deployment supports W1/42 only.")
        if any(parse_label(checkpoint(b,identity)[0]["label"])[:2]!=batch for b in recovered):
            p.error("Resume one window and function seed at a time.")
    done=set()
    for b in recovered:
        m,data=checkpoint(b,identity)
        if m["complete"]: done.add(m["label"])
        if args.extract:
            for n,v in data.items(): stash(args.extract/n,v)
            stash(args.extract/"receipts"/(export_prefix(m["label"])+m["label"]+"_"+sha(b)[:16]+".zip"),b)
    if args.extract and not args.output:
        print("Verified units", sorted(done),"checkpoints",len(recovered))
        return
    tag = f"{args.window}_f{args.function_seed}_{args.stage}"
    target=args.output or ROOT/"output"/("PBIR_Disjoint_D2_"+tag+"_T4.ipynb")
    includes_base = args.stage != "paired" and args.function_seed==42
    scope = ("本批包含等权、三个匹配预算 PPO 及传统策略和 XGBoost。" if includes_base else "共用基线单独验收。")
    generation = ("本批仅运行基线，不读取模型密钥。" if args.stage=="baseline" else
        f"本批的生成种子为 {args.function_seed}。两个来源各筛选一份函数，每份函数交叉三个 PPO 种子和四个奖励臂。"
        "仅生成单元通过 Colab Secrets 读取 DASHSCOPE_API_KEY。请勿将密钥粘贴进单元格。")
    intro=(f"# D2 五股组合 · {args.window}\n" + scope + generation +
           "每格输出保留压缩回执。保存带输出的笔记本供离线复核和 --resume 续跑。")
    setup="#@title 校验私有输入与 T4 环境\nBUNDLE_SHA = "+repr(identity)+"\nBUNDLE = "+literal(source)+"\nRESTORE = [\n"+ "".join(
        "("+repr(sha(b))+", "+literal(b)+"),\n" for b in recovered)+"]\n"+SETUP
    cells=[make_cell("markdown","scope",intro),make_cell("code","setup",setup)]
    for label in labels(*batch):
        unit = parse_label(label)[2]
        baseline = unit.startswith("baseline_") or unit == "traditional"
        if label in done or (args.stage == "baseline" and not baseline) or (args.stage == "paired" and baseline):
            continue
        cells.append(make_cell("code",label,"#@title "+label+"\nsession.run("+repr(label)+")\n"))
    cells.append(make_cell("code","status",'#@title 当前已验证单元\nprint("D2_VERIFIED",sorted(session.done))\n'))
    nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={"accelerator":"GPU","colab":{"gpuType":"T4",
        "name":target.name,"provenance":[]},"kernelspec":{"name":"python3","display_name":"Python 3"}})
    blob=json.dumps(nb,indent=1,ensure_ascii=False).encode()
    stash(target,blob)
    print("D2 notebook",target,"sha256",sha(blob),"package",identity,"units",len(cells)-3)


if __name__=="__main__":
    main()
