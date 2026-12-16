"""Offline preparation for D1. Build isolated T4 queues with fresh function searches.

The D1 worker is the already verified counterpart. No D2 artifact, selected code,
results, credentials or training process enters this step. Keep the output private.
"""
import argparse
import ast
import inspect
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT)]
from build_d2_colab import guard_file, members, sha, stash, SOURCES
from build_revision_colab import prior_bundle
from prepare_d1_counterpart import build as prepare, D2_PACKAGE, one, payload
import d2_window_queue as single

D1_PACKAGE = "75dabc21336f13b2f3fac090c2e4a3ce7e6f3ea0041602f7cf17d1c05f42de7e"
PAIRS = (("W1","W2"), ("W3","W4"), ("W5","W6"))
DEFAULT = ROOT/"results/d1_t4_matched"
ENGINE = ("scripts/d2_generate.py","scripts/d2_study.py","scripts/build_d2_colab.py")
REPORT_FILES = ("d2_window_stats","d2_window_readout","d2_cash_replay","d2_window_archive")
# Reopening an accepted two-window deployment must keep its exact offline
# tools. Fresh deployments also support a third window in the recovery queue.
FIRST_HELPERS = {
    "scripts/d2_parallel_queue.py": "0717dab2533707de2d4f0c11accced683cd16e84f0a0ae2a91ec921d5f19a4ac",
    "scripts/d2_queue_status.py": "21c19fcf31ab8da32b3ab19026db32ddc79038e9f3d17a547dff188c4d88f7c7",
}


def source(stem):
    return (ROOT/"scripts"/(stem+".py")).read_text(encoding="utf-8")


def intake_module():
    """Share receipt checks with D2, while pinning D1's own worker and all W1 seeds."""
    head = f'''"""Private D1 queue verification, built by prepare_d1_parallel.py."""
import json
from pathlib import Path
from build_d2_colab import (checkpoint, collect, export_prefix, labels, parse_label,
                            project_bundle, sha, stash, WINDOWS, FUNCTION_SEEDS)
from build_revision_colab import prior_bundle
ROOT = Path(__file__).resolve().parents[1]
PILOT_RUNTIME = {single.PILOT_RUNTIME!r}
BUNDLE_ID = {D1_PACKAGE!r}


def scope(window):
    return [k for s in FUNCTION_SEEDS for k in labels(window,s)]


def check_sources(window):
    raw = project_bundle()
    if (window not in WINDOWS or sha(raw) != BUNDLE_ID or
            prior_bundle(ROOT/"private/PBIR_D1_W1_f42_T4.ipynb") != raw):
        raise ValueError("Unrecognized D1 package or window")
    return raw


'''
    verify = one(inspect.getsource(single.validate),
                 'json.loads(RUNTIME.read_bytes())["runtime"] if RUNTIME.exists() else PILOT_RUNTIME',
                 'PILOT_RUNTIME.copy()')
    return head + '\n\n'.join([verify,inspect.getsource(single.checked_snapshot),inspect.getsource(single.extract)])


def pair_module():
    text = source("d2_parallel_queue")
    if text.count("WINDOWS[1:]") != 2:
        raise ValueError("Unexpected scheduler window gate")
    text = text.replace("WINDOWS[1:]","WINDOWS")
    text = one(text,"W1 is already finalized separately","Unrecognized D1 window")
    # The legacy W1/42 prefix is empty. A literal '__source_' test would omit
    # the first two D1 generators when other D1 windows are already complete.
    for label,count in (("source",2),("arms",1)):
        pattern = f'"__{label}_" in u'
        if text.count(pattern)!=count:
            raise ValueError("Scheduler label handling changed")
        text=text.replace(pattern,f'parse_label(u)[2].startswith("{label}_")')
    return text.replace("D2","D1")


def tools():
    """Only the notebook interface and offline reporting labels differ."""
    verify = source("verify_d2_window")
    verify = '"""Verify one D1 window in a matched panel queue."""\n'+verify[verify.index("import argparse"):]
    if verify.count("WINDOWS[1:]")!=2:
        raise ValueError("Check the intake window gate")
    verify=one(verify.replace("WINDOWS[1:]","WINDOWS"),
               "Use verify_w1_followup.py for the W1 pilot and its two follow-up seeds","Unknown D1 window")
    status=one(source("d2_queue_status"),'"__source_" in meta["label"]','kind(meta["label"])=="source"')
    wrappers={"d2_window_queue":intake_module(),"d2_parallel_queue":pair_module(),
              "d2_queue_status":status.replace("D2","D1"),"verify_d1_window":verify}
    for stem in REPORT_FILES:
        wrappers[stem]=source(stem).replace("D2","D1")
    for stem,text in wrappers.items():
        name="scripts/"+stem+".py"
        if name in SOURCES:
            raise ValueError("A notebook helper cannot overwrite the training worker")
        compile(text,name,"exec")
        yield name,text.encode()


def preflight(d1):
    nb = d1/"private/PBIR_D1_W1_f42_T4.ipynb"
    raw=prior_bundle(nb)
    if sha(raw)!=D1_PACKAGE:
        raise ValueError("D1 pilot differs from reviewed counterpart")
    all_files=members(raw)
    changed={k for k in SOURCES if all_files[k]!=(ROOT/k).read_bytes()}
    if changed!=set(ENGINE):
        raise ValueError("Unexpected differences in D1 worker")
    d2plan=json.loads((ROOT/"configs/revision/d2_study_v1.json").read_bytes())
    d1plan=json.loads(all_files["configs/revision/d1_study_v1.json"])
    for key in ("panels","selected_ppo","ppo_fixed","portfolio","pbir","llm","generation",
                "windows","function_seeds","ppo_seeds","sources","arms","analysis"):
        if d1plan[key]!=d2plan[key]:
            raise ValueError("Different protocol: "+key)
    if set(d1plan["panels"]["D1"]) & set(d2plan["panels"]["D2"]):
        raise ValueError("Overlapping panel membership")
    from scripts.d2_study import prepared
    ref=[dict(window=w,source_period=p["source_period"],splits=p["splits"],
              dates=p["scored_dates"]) for w in d2plan["windows"] for p in (prepared(w),)]
    verify = """import json
from scripts.d2_study import prepared
print(json.dumps([dict(window=w,source_period=p['source_period'],splits=p['splits'],
       dates=p['scored_dates']) for w in ('W1','W2','W3','W4','W5','W6') for p in (prepared(w),)]))
"""
    if json.loads(subprocess.check_output([sys.executable,"-B","-c",verify],cwd=d1))!=ref:
        raise ValueError("Different D1 source, train, validation or scoring calendar")
    return dict(D1=D1_PACKAGE,D2=D2_PACKAGE,identical_worker_files=len(SOURCES)-len(changed),
                different_adapters=sorted(changed),model=d1plan["llm"]["model"],panels=d1plan["panels"],
                common_dates=sum(len(x["dates"]) for x in ref),calendar_sha256=sha(payload(ref)),
                runtime=single.PILOT_RUNTIME)


def verify_templates(d1):
    from build_d2_colab import labels, parse_label
    from build_revision_colab import notebook_assignments
    wanted={k for pair in PAIRS for w in pair for s in (42,123,456) for k in labels(w,s)}
    found=set()
    checks={}
    for windows in PAIRS:
        nb=d1/"private"/("PBIR_D1_"+''.join(windows)+"_Parallel_T4.ipynb")
        if sha(prior_bundle(nb))!=D1_PACKAGE:
            raise ValueError("Mismatched worker bundle")
        fields=notebook_assignments(nb)
        literal=lambda k:ast.literal_eval(fields[k])
        data=json.loads(nb.read_bytes())
        order=literal("order")
        left=[k for s in (42,123,456) for k in labels(windows[0],s)]
        right=[k for s in (42,123,456) for k in labels(windows[1],s)]
        if (literal("paired_windows")!=windows or order!=list(zip(left,right)) or
                literal("expected_runtime")!=single.PILOT_RUNTIME or literal("RESTORE") or
                literal("restored_units") or len(data["cells"])!=31 or
                any(c.get("outputs") or c.get("execution_count") for c in data["cells"])):
            raise ValueError("Unexpected work, recovery data, or notebook outputs")
        for pair,cell in zip(order,data["cells"][2:-1]):
            call=ast.parse("".join(cell["source"])).body
            if (len(call)!=1 or not isinstance(call[0],ast.Expr) or
                    ast.unparse(call[0].value)!=ast.unparse(ast.parse(f"run_pair({pair!r})").body[0].value)
                    or found.intersection(pair)):
                raise ValueError("Duplicate or changed D1 task")
            found.update(pair)
        checks[nb.name]=sha(nb.read_bytes())
    counts={kind:sum(parse_label(k)[2].startswith(kind) for k in found)
            for kind in ("baseline","traditional","source","arms")}
    if (wanted!=found or len(found)!=168 or
            counts!=dict(baseline=18,traditional=6,source=36,arms=108)):
        raise ValueError("D1 schedule incomplete")
    return dict(templates=checks,units=counts,policies=counts["arms"]*4)


def build(d1):
    d1=d1.resolve()
    if not d1.is_relative_to((ROOT/"results").resolve()) or d1==ROOT/"results":
        raise ValueError("D1 must have an isolated private directory under results")
    prepare(d1)
    study=preflight(d1)
    helpers={}
    manifest = d1/"matched_queues.json"
    previous = json.loads(manifest.read_bytes())["helpers"] if manifest.is_file() else {}
    for n,raw in tools():
        if n in FIRST_HELPERS and previous.get(n)==FIRST_HELPERS[n]:
            raw=(d1/n).read_bytes()
            if sha(raw)!=FIRST_HELPERS[n]:
                raise ValueError("Changed archived D1 helper")
        guard_file(n,raw)
        stash(d1/n,raw)
        helpers[n]=sha(raw)
    for pair in PAIRS:
        name="private/PBIR_D1_"+''.join(pair)+"_Parallel_T4.ipynb"
        subprocess.run([sys.executable,"-B","scripts/d2_parallel_queue.py","--windows",*pair,
                        "--template",name],cwd=d1,check=True)
    audit=verify_templates(d1)
    stash(d1/"matched_queues.json",payload(dict(state="prepared_offline",**study,**audit,helpers=helpers)))
    print("D1 templates only:",study["common_dates"],"dates,",audit["policies"],"planned policies, no training")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=DEFAULT)
    build(ap.parse_args().output)
