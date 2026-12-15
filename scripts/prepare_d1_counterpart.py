"""Build a local, separate D1 counterpart to a pinned D2 deployment. Never train or call an LLM."""
import argparse
import ast
from pathlib import Path
import json
import pickle
import subprocess
import sys
from build_d2_colab import members, project_bundle, stash, guard_file, sha, SOURCES
from build_revision_colab import prior_bundle

ROOT=Path(__file__).resolve().parents[1]
D2_PACKAGE="24a260342ac5041fb6a5d0e9f836828991add925c9a9ed6a2be580974bad1765"
D1_DATA="046ff739f07b56b97a1c2d52a7e30f46e2e665d9a8ee6db865794ced623d31f9"
SOURCE_ADAPTER="scripts/d2_generate.py"
STUDY_ADAPTER="scripts/d2_study.py"
PACKER="scripts/build_d2_colab.py"
PRIVATE="data/revision/historical_d1_matched_v1"
ADDITIONAL=("scripts/build_revision_colab.py","scripts/extract_colab_checkpoints.py","scripts/audit_d2_colab.py",
            "scripts/assemble_d2_batches.py","scripts/d2_diagnostics.py","scripts/d2_intervals.py")

# The first offline D1 package included W1-only reporting helpers. They are not
# part of the training bundle. Preserve an exact archived set on re-verification.
ARCHIVED_REPORTERS = {
    "scripts/d2_intervals.py": "d7308dcf6f8e5aa26bbe7c398e8ff68622a5dedd26bfe80ac6b8ae1fe582ac52",
    "scripts/d2_diagnostics.py": "098fd4074e38ebdfc3a9cbde72c7499d2c340144b02204775fb4ad22ec004817",
    "scripts/assemble_d2_batches.py": "b71331a07e6929ee13c7fb8f54d14dde80808000c4212379534ae0ce19439aad",
}


def offline_helpers(folder):
    helpers = {n: (ROOT/n).read_bytes() for n in ADDITIONAL}
    if (folder/"matched_preflight.json").is_file() and all(
            (folder/n).is_file() and sha((folder/n).read_bytes()) == h
            for n,h in ARCHIVED_REPORTERS.items()):
        helpers.update({n: (folder/n).read_bytes() for n in ARCHIVED_REPORTERS})
    return helpers


def payload(obj):
    return (json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()


def one(raw,original,revised):
    if raw.count(original)!=1:raise ValueError("Template changed at "+original[:60])
    return raw.replace(original,revised)


def function_text(text):
    return {item.name:ast.dump(item) for item in ast.parse(text).body if isinstance(item,ast.FunctionDef)}


def d1_inputs(fs):
    cfg=json.loads(fs["configs/revision/d2_study_v1.json"])
    names=cfg["panels"]["D1"]
    source=(ROOT/"data/portfolio_5stocks.pkl").read_bytes()
    if sha(source)!=D1_DATA:raise ValueError("Changed D1 stock history")
    full=pickle.loads(source)
    ref=pickle.loads(fs[cfg["input_dir"]+"/portfolio_historical_d2.pkl"])
    days=sorted(k for k in full if "2019-01-01"<=k<="2023-12-31")
    if days!=sorted(ref) or any(set(full[k]["price"])!=set(names) for k in days):
        raise ValueError("D1 does not match D2 calendar or frozen D1 symbols")
    # Use the locked ticker order. The vendor pickle stores keys in alphabetical order.
    subset={k:{"price":{s:full[k]["price"][s] for s in names}} for k in days}
    actions=json.loads((ROOT/"configs/actions/finsaber_historical_splits.json").read_bytes())
    actions["tickers"]=names
    actions["events"]=[x for x in actions["events"] if x["ticker"] in names]
    if [(x["ticker"],x["date"],x["ratio"]) for x in actions["events"]]!=[
            ("TSLA","2020-08-31",5),("AMZN","2022-06-06",20),("TSLA","2022-08-25",3)]:
        raise ValueError("Unexpected D1 split events")
    reference=json.loads(fs[cfg["input_dir"]+"/provenance.json"])["windows"]
    windows={w:{k:v for k,v in r.items() if k!="config"} for w,r in reference.items()}
    meta=dict(tickers=names,windows=windows,original_d1_sha256=D1_DATA,reference_d2_bundle=D2_PACKAGE,
              note="D1 only. Window boundaries shared with D2. No D2 stock data or generated artifacts.")
    values={"portfolio_historical_d1.pkl":pickle.dumps(subset,protocol=4),"splits.json":payload(actions),
            "provenance.json":payload(meta)}
    cfg.update(study="D1-matched-end-to-end-v1",design="D1 development panel. No new tuning. Matched to D2-end-to-end-v1.",
               frozen_on="2026-12-12",input_dir=PRIVATE,hashes={k:sha(v) for k,v in values.items()})
    return {**{PRIVATE+"/"+k:v for k,v in values.items()},"configs/revision/d1_study_v1.json":payload(cfg)}


def adapters(fs,syms):
    study=fs[STUDY_ADAPTER].decode()
    for a,b in [('d2_study_v1.json','d1_study_v1.json'),('portfolio_historical_d2.pkl','portfolio_historical_d1.pkl'),
                ('tickers = plan["panels"]["D2"]','tickers = plan["panels"]["D1"]'),
                ('set(tickers) & set(plan["panels"]["D1"])','set(tickers) & set(plan["panels"]["D2"])')]:
        study=one(study,a,b)
    gen=fs[SOURCE_ADAPTER].decode()
    original=function_text(gen)
    gen=one(gen,'SYMS = ["CSCO","NKE","UNH","XOM","CAT"]',"SYMS = "+repr(syms))
    gen=one(gen,'dataset="historical_D2_disjoint_v1"','dataset="historical_D1_matched_v1"')
    # D2's source ledger is empty. D1 must include only corporate actions
    # that were effective within this particular generation period.
    gen=one(gen,'    if ledger["events"]:\n        raise ValueError("This frozen historical D2 ledger should contain no splits")',
            '    ledger = dict(ledger, events=[e for e in ledger["events"] if start <= e["date"] <= end])')
    revised=function_text(gen)
    if set(original)!=set(revised) or {k for k in original if original[k]!=revised[k]}!={"source_cfg","generate"}:
        raise ValueError("Unexpected changes in generation adapter")
    pack=fs[PACKER].decode()
    for a,b in [('d2_study_v1.json','d1_study_v1.json'),('data/revision/historical_disjoint_v1',PRIVATE),
                ('portfolio_historical_d2.pkl','portfolio_historical_d1.pkl')]:
        pack=one(pack,a,b)
    pack=pack.replace("PBIR_T4_d2_", "PBIR_T4_d1_").replace("pbir-d2-","pbir-d1-").replace("D2","D1")
    return {STUDY_ADAPTER:study.encode(),SOURCE_ADAPTER:gen.encode(),PACKER:pack.encode()}


def build(folder):
    bundle=project_bundle()
    if sha(bundle)!=D2_PACKAGE:raise ValueError("D2 frozen sources or inputs changed")
    orig=members(bundle)
    inputs=d1_inputs(orig)
    plan=json.loads(inputs["configs/revision/d1_study_v1.json"])
    code={k:orig[k] for k in SOURCES}
    changes=adapters(code,plan["panels"]["D1"])
    code.update(changes)
    common={n:sha(code[n]) for n in SOURCES if n not in changes}
    if any(sha(orig[n])!=h for n,h in common.items()):raise ValueError("Shared engine changed")
    code.update(offline_helpers(folder))
    for n,b in {**inputs,**code}.items():
        guard_file(n,b)
        if n.endswith(".py"):compile(b,n,"exec")
        stash(folder/n,b)
    verify = """
import json, tempfile
from pathlib import Path
from scripts.d2_study import prepared, PLAN
from scripts.d2_generate import source_cfg, identity
from split_adjustment import split_factors
p=json.loads(PLAN.read_bytes())
rows=[]
for w in p["windows"]:
    spec=prepared(w)
    assert spec["tickers"]==p["panels"]["D1"] and spec["study"]=="D1-matched-end-to-end-v1"
    for source in p["sources"]:
        identity(spec,w,source,42)
        with tempfile.TemporaryDirectory() as temp:
            config,info=source_cfg(spec,source,temp)
            ledger=config["data"]["observation_splits"]
            split_factors(ledger,spec["tickers"],[info["first"],info["last"]])
            assert all(info["first"]<=x["date"]<=info["last"] for x in ledger["events"])
            rows.append(dict(window=w,source=source,scored=len(spec["scored_dates"]),days=info["days"],events=len(ledger["events"])))
print(json.dumps(rows))
"""
    rows=json.loads(subprocess.check_output([sys.executable,"-c",verify],cwd=folder))
    if len(rows)!=12 or sum(r["scored"] for r in rows)!=2*629:raise ValueError("Calendar mismatch")
    target=folder/"private/PBIR_D1_W1_f42_T4.ipynb"
    if not target.is_file():
        subprocess.run([sys.executable,PACKER,"--window","W1","--stage","window","--function-seed","42",
                        "--output",str(target.resolve())],cwd=folder,check=True)
    embedded=members(prior_bundle(target))
    if embedded!={**inputs,**{n:code[n] for n in SOURCES}}:raise ValueError("Notebook fingerprint changed")
    n=json.loads(target.read_bytes())
    if len(n["cells"])!=15 or any(c.get("outputs") for c in n["cells"]):raise ValueError("Not an unexecuted D1 template")
    record=dict(state="offline_prepared_not_executed",d2_reference=D2_PACKAGE,notebook_sha256=sha(target.read_bytes()),
                engine_identical=common,adapters={k:sha(v) for k,v in changes.items()},windows=rows,
                d1_input_hashes=plan["hashes"],model=plan["llm"]["model"])
    stash(folder/"matched_preflight.json",payload(record))
    print(len(common),"identical files,",len(rows),"source calendars, no training or API calls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"results/d1_counterpart_20261212")
    folder=p.parse_args().output.resolve()
    if not folder.is_relative_to(ROOT/"results") or folder==ROOT/"results":
        p.error("Use an isolated directory under results/")
    build(folder)
