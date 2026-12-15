"""Plan, execute or resume the D2 study. Default operation only prints the matrix."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.d2_study import PLAN, prepared


def jobs(scope,root):
    plan=json.loads(PLAN.read_bytes())
    target=plan["launch"] if scope=="launch" else plan
    base=["--results-root",str(root)]
    for w in target["windows"]:
        for p in target["ppo_seeds"]:
            yield "baseline",["d2_evaluate.py","baseline","--window",w,"--seed",str(p),*base]
        yield "traditional",["d2_traditional.py","--window",w,*base]
    for w in target["windows"]:
        for f in target["function_seeds"]:
            for src in plan["sources"]:
                yield "generate",["d2_generate.py","--window",w,"--source",src,"--seed",str(f),"--root",str(root)]
            for src in plan["sources"]:
                for p in target["ppo_seeds"]:
                    yield "evaluate",["d2_evaluate.py","four-arm","--window",w,"--source",src,
                        "--function-seed",str(f),"--seed",str(p),*base]
    yield "report",["d2_evaluate.py","report","--scope",scope,*base]
    yield "report",["d2_intervals.py","--scope",scope,*base,
                    "--output",str(root/"reports"/scope/"paired_date_block_intervals.json")]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["plan","execute"],nargs="?",default="plan")
    ap.add_argument("--scope",choices=["launch","full"],default="launch")
    ap.add_argument("--results-root",type=Path,default=ROOT/"results"/"d2_end_to_end_v1")
    ap.add_argument("--only",choices=["all","baseline","traditional","generate","evaluate","report"],default="all")
    args=ap.parse_args()
    root=args.results_root.resolve()
    included=list((kind,cmd) for kind,cmd in jobs(args.scope,root) if args.only in ("all",kind))
    counts={k:sum(g==k for g,_ in included) for k in sorted({g for g,_ in included})}
    print(json.dumps({"scope":args.scope,"action":args.action,"command_counts":counts,
        "four_arm_training_count":counts.get("evaluate",0)*4},indent=2),flush=True)
    if args.action=="plan": return
    for kind,cmd in included:
        env=os.environ.copy()
        if kind!="generate": env.pop("DASHSCOPE_API_KEY",None)
        for k in ("OPENAI_API_KEY","QWEN_API_KEY"): env.pop(k,None)
        if kind=="generate":
            # A valid completed source can be reused even when a key is unavailable.
            w=cmd[cmd.index("--window")+1]; src=cmd[cmd.index("--source")+1]; seed=int(cmd[cmd.index("--seed")+1])
            from scripts.d2_generate import directory, verify_selected
            path=directory(root,w,src,seed)
            if (path/"selection.json").is_file():
                verify_selected(root,prepared(w),w,src,seed)
                print("Verified existing source",w,src,seed,flush=True)
                continue
            if not env.get("DASHSCOPE_API_KEY"):
                raise SystemExit("Generation pending. Add DASHSCOPE_API_KEY as a runtime secret. Baselines remain reusable.")
        print("Running",*cmd,flush=True)
        subprocess.run([sys.executable,str(ROOT/"scripts"/cmd[0]),*cmd[1:]],cwd=ROOT,env=env,check=True)


if __name__=="__main__": main()
