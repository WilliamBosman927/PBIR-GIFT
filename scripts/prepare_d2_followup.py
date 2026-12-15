"""Build and verify the 17 remaining private D2 notebooks offline. Never execute their cells."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.d2_study import PLAN, prepared
from scripts.d2_run import jobs
from build_revision_colab import prior_bundle
import build_d2_colab as colab


def command_key(label):
    command, _ = colab.group(label)
    return (Path(command[0]).name, *command[1:])


def expected(scope):
    return Counter(tuple(cmd[:-2]) for kind,cmd in jobs(scope, Path("unused")) if kind != "report")


def build(folder):
    plan = json.loads(PLAN.read_bytes())
    target = expected("full") - expected("launch")
    found = Counter()
    batches = []
    bundle = colab.project_bundle()
    for w in plan["windows"]:
        spec = prepared(w)
        for f in plan["function_seeds"]:
            if w in plan["launch"]["windows"] and f in plan["launch"]["function_seeds"]:
                continue
            dest = folder / f"PBIR_D2_{w}_f{f}_T4.ipynb"
            colab.main(["--window",w,"--function-seed",str(f),"--stage","window","--output",str(dest)])
            nb = json.loads(dest.read_bytes())
            if prior_bundle(dest)!=bundle or nb["metadata"]["colab"]["gpuType"]!="T4":
                raise ValueError("Unexpected deployment or accelerator")
            ids = [c["id"] for c in nb["cells"]]
            labels = colab.labels(w,f)
            if ids != ["scope","setup",*labels,"status"]:
                raise ValueError(f"Incorrect notebook cell order in {dest.name}")
            for cell in nb["cells"]:
                if cell["cell_type"]!="code":
                    continue
                src = "".join(cell["source"])
                if cell["execution_count"] is not None or cell["outputs"]:
                    raise ValueError("Expected clean unexecuted input notebooks")
                compile(src,cell["id"],"exec")
                if cell["id"] in labels:
                    expected_call = ast.parse(f"session.run({cell['id']!r})")
                    if ast.dump(ast.parse(src))!=ast.dump(expected_call):
                        raise ValueError("Cell does not match its batch label")
                    found[command_key(cell["id"])] += 1
            batches.append(dict(window=w,function_seed=f,study_fingerprint=spec["fingerprint"],
                notebook=dest.name,sha256=colab.sha(dest.read_bytes()),units=labels,
                baselines=f==42,scored_dates=len(spec["scored_dates"])))
    if found!=target or any(count!=1 for count in found.values()):
        raise ValueError("Followup jobs differ from full matrix minus launch")
    sources = sum(k[0]=="d2_generate.py" for k in found)
    candidates = plan["generation"]["sample_count"]
    rounds = plan["generation"]["max_iterations"]
    summary = dict(state="prepared_only", bundle_sha256=colab.sha(bundle), notebook_count=len(batches),
        shared_ppo_jobs=sum(k[0:2]==("d2_evaluate.py","baseline") for k in found),
        traditional_groups=sum(k[0]=="d2_traditional.py" for k in found),
        generation_jobs=sources, planned_requests_max_excluding_retries=sources*rounds*(candidates+1),
        screening_ppo_max=sources*rounds*candidates,
        frozen_function_ppo=sum(k[0:2]==("d2_evaluate.py","four-arm") for k in found)*len(colab.ARMS))
    colab.stash(folder/"manifest.json",(json.dumps(dict(summary=summary,batches=batches),indent=2)+"\n").encode())
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    print(json.dumps(build(parser.parse_args().output_dir),indent=2))
