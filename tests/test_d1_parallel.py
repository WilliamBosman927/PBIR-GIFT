"""Offline counterpart tests. No model calls, GPU sessions or private exports."""
from pathlib import Path
import json
import subprocess
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT)]
import prepare_d1_parallel as q
from build_d2_colab import SOURCES, group
from d2_window_queue import PILOT_RUNTIME


def test_d1_adapters_leave_frozen_workers_unchanged():
    wrappers=dict(q.tools())
    assert not set(SOURCES).intersection(wrappers)
    assert q.D1_PACKAGE!=q.D2_PACKAGE
    assert len(q.PAIRS)==3
    assert {w for pair in q.PAIRS for w in pair}=={f"W{i}" for i in range(1,7)}


def test_w1_first_source_can_run_in_isolation(monkeypatch):
    """The D1 W1/42 legacy label has no '__source_' prefix."""
    from types import SimpleNamespace
    wrapper=dict(q.tools())["scripts/d2_parallel_queue.py"]
    env={"__file__":str(ROOT/"scripts/d2_parallel_queue.py"),"__name__":"test_only"}
    exec(wrapper,env)
    assert env["windows_ok"](("W1","W2"))==("W1","W2")
    calls=[]
    def lookup(key):
        calls.append(key)
        return "fake-value"
    monkeypatch.setitem(sys.modules,"google.colab",SimpleNamespace(userdata=SimpleNamespace(get=lookup)))
    class Task:
        def __init__(self,cmd,env,**kwargs):
            assert cmd[1:-2]==group("source_pure_gift")[0]
            assert env["DASHSCOPE_API_KEY"]=="fake-value"
            self.returncode=0
        def poll(self):
            return 0
    seen=[]
    def gather(k):
        seen.append(k)
        return {"cell.json":b"raw"} if len(seen)>1 else {}
    monkeypatch.setattr(subprocess,"Popen",Task)
    state=SimpleNamespace(done=set(),runtime=PILOT_RUNTIME,project=ROOT,root=ROOT,
                          gather=gather,publish=lambda k,ok,fs:None)
    order=[("source_pure_gift",)]
    run=env["prepare_pair"](state,order,state.runtime,[],{},lambda:(8,10))
    run(order[0])
    assert state.done=={"source_pure_gift"}
    assert calls==["DASHSCOPE_API_KEY"]


def test_matched_templates_if_present(tmp_path):
    root=q.DEFAULT
    if not (root/"matched_queues.json").is_file():
        pytest.skip("Requires private matched D1 templates")
    raw=json.loads((root/"matched_queues.json").read_bytes())
    assert raw["common_dates"]==629 and raw["identical_worker_files"]==29
    assert raw["runtime"]==PILOT_RUNTIME and raw["policies"]==432
    info=q.verify_templates(root)
    assert info["templates"]==raw["templates"]
    templates=sorted((root/"private").glob("*_Parallel_T4.ipynb"))
    assert len(templates)==3
    run=subprocess.run([sys.executable,"-B","scripts/verify_d1_window.py","--window","W1",
                        "--template",str(templates[0]),"--snapshot",str(templates[0]),
                        "--extract",str(tmp_path),"--require-complete"],cwd=root,
                        capture_output=True,text=True)
    assert run.returncode==2 and "0 / 28" in run.stdout,(run.stderr,run.stdout)
    assert not (tmp_path/"analysis_input").exists()
