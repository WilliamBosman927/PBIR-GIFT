"""Offline scheduling and integrity tests. No actual provider, GPU, or PPO calls."""
import ast
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import d2_parallel_queue as pq
import d2_window_queue as sq
from build_d2_colab import META, group, parse_label, sha
from build_revision_colab import notebook_assignments, prior_bundle
from revision_checkpoints import archive


def fake(monkeypatch, completed=(), failed=None, ram=(9, 12), preexisting=None,
         windows=("W3", "W4")):
    calls, started, sent, active, peak = [], [], [], set(), []
    state = SimpleNamespace(project=ROOT, root=Path("unused"), done=set(completed),
                            runtime={"gpu": "Tesla T4"})
    order = pq.batches(windows, set(completed))
    by_cmd = {tuple(group(k)[0]): k for batch in order for k in batch}
    counters = {}

    class Process:
        def __init__(self, cmd, env, cwd, stdout, stderr):
            self.label = by_cmd[tuple(cmd[1:-2])]
            self.n = 0
            assert cwd == ROOT
            assert env["GIFT_TORCH_DEVICE"] == "cuda"
            assert env["MKL_NUM_THREADS"] == env["OMP_NUM_THREADS"] == "1"
            assert "OPENAI_API_KEY" not in env and "QWEN_API_KEY" not in env
            assert stdout == stderr == subprocess.DEVNULL
            source = "__source_" in self.label
            assert env.get("DASHSCOPE_API_KEY") == ("fake-only" if source else None)
            assert cmd[-2:] == ["--root" if source else "--results-root", "unused"]
            assert self.label not in active
            active.add(self.label)
            started.append(self.label)
            peak.append(len(active))
            counters[self.label] = 1

        def poll(self):
            self.n += 1
            if self.n < 3:
                return None
            active.discard(self.label)
            return int(self.label == failed)

    def lookup(key):
        calls.append(key)
        return "fake-only"

    def gather(k):
        path = group(k)[1][0]
        if k not in counters:
            return preexisting or {}
        return {path + "cell.json": b"value"}

    state.gather = gather
    state.publish = lambda k, done, fs: sent.append((k, done, tuple(fs)))
    monkeypatch.setattr(subprocess, "Popen", Process)
    clock = iter(range(0, 100000, 20))
    # Isolate scheduler time from pytest and the surrounding interpreter.
    monkeypatch.setitem(sys.modules, "time", SimpleNamespace(monotonic=lambda:next(clock), sleep=lambda x:None))
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(userdata=SimpleNamespace(get=lookup)))
    for name in ["OPENAI_API_KEY", "QWEN_API_KEY", "DASHSCOPE_API_KEY"]:
        monkeypatch.setenv(name, "must-be-cleared")
    g = dict(session=state, sys=sys, order=order, expected_runtime=state.runtime,
             restored_units=completed, restore_hashes={})
    exec(pq.driver().replace("restore_hashes, resources)", "restore_hashes, supplied)"),
         dict_for_exec := {**g, "supplied":lambda:ram})
    return dict_for_exec["run_pair"], order, started, calls, sent, peak, state


@pytest.mark.parametrize("ram,workers", [((10,12),2), ((4,14),1), ((9,2),1), ((None,None),1)])
def test_no_duplicated_work_or_credentials(monkeypatch, ram, workers, capsys):
    run, order, started, calls, sent, peak, s = fake(monkeypatch, ram=ram)
    for batch in order:
        run(batch)
    assert max(peak) == workers and len(started) == len(set(started)) == 56
    for w in ("W3", "W4"):
        assert [u for u in started if u.startswith(w)] == sq.scope(w)
    assert {k for k, done, _ in sent if done} == set(started) == s.done
    assert sum(not done for _, done, _ in sent) == 12
    assert calls == ["DASHSCOPE_API_KEY"]
    output = capsys.readouterr().out
    assert "fake-only" not in output and "must-be-cleared" not in output
    with pytest.raises(RuntimeError, match="order"):
        run(order[-1])


def test_worker_failure_preserves_success_and_stops(monkeypatch):
    f = sq.scope("W3")[4]
    completed = sq.scope("W3")[:4] + sq.scope("W4")[:4]
    run, order, started, calls, sent, peak, s = fake(monkeypatch, completed=completed, failed=f)
    with pytest.raises(RuntimeError, match="Worker failed"):
        run(order[0])
    assert f not in s.done and order[0][1] in s.done
    assert [done for k, done, _ in sent if k == f] == [False]
    with pytest.raises(RuntimeError, match="Stopped"):
        run(order[1])
    assert calls == ["DASHSCOPE_API_KEY"] and started == list(order[0])


def test_asymmetric_resume_without_secrets(monkeypatch):
    completed = sq.scope("W3")[:-1] + sq.scope("W4")[:-3]
    run, order, started, calls, _, _, s = fake(monkeypatch, completed=completed)
    assert list(map(len,order)) == [2,1,1]
    for batch in order:
        run(batch)
    assert not calls and len(s.done) == 56 and len(started) == 4


def test_three_windows_with_only_two_concurrent_workers(monkeypatch):
    windows = ("W2","W3","W4")
    completed = sq.scope("W2")[:14]
    run, order, started, calls, sent, peak, state = fake(
        monkeypatch,completed=completed,windows=windows)
    assert len(order)==35 and all(len(pair)==2 for pair in order)
    assert sum(all("__source_" in k for k in pair) for pair in order)==7
    for batch in order:
        assert len({parse_label(k)[0] for k in batch})==len(batch)
        run(batch)
    assert len(started)==len(set(started))==70 and max(peak)==2
    assert not set(started).intersection(completed)
    assert len(state.done)==84 and len(calls)==1
    for w in windows:
        assert [u for u in started if u.startswith(w)]==[u for u in sq.scope(w) if u not in completed]
    assert {k for k,ok,_ in sent if ok}==set(started)
    assert sum(not ok for _,ok,_ in sent)==15


def test_recovery_snapshot_if_present(tmp_path):
    path = ROOT/"results/d2_w2_20261214/snapshots/W2_live_08dc85148ff08cbe.ipynb"
    if not path.exists() or not (sq.FOLDER/"manifest.json").exists():
        pytest.skip("Private recovery inputs required")
    from d2_queue_status import inspect_queue
    out = tmp_path/"resume.ipynb"
    windows = ("W2","W3","W4")
    pq.build(windows,out,[path])
    before = inspect_queue(out,out)
    assert not before["queue_finished"]
    assert [before["windows"][w]["completed_units"] for w in windows]==[14,0,0]
    assert before["windows"]["W2"]["next_unconfirmed"]=="W2_f123__arms_pure_gift_29"
    for w in windows:
        ready = sq.extract(w,out,out,tmp_path/w)
        assert ready==(set(sq.scope(w)[:14]) if w=="W2" else set())
    assert sha(prior_bundle(out))==pq.BUNDLE_ID
    for count in (1,4):
        with pytest.raises(ValueError):
            pq.batches(tuple(f"W{i+2}" for i in range(count)),set())


def test_reject_dirty_or_unexpected_worker(monkeypatch):
    with pytest.raises(RuntimeError, match="Unarchived"):
        fake(monkeypatch, preexisting={"generation/W3/file":b"different"})
    run, order, started, *_ = fake(monkeypatch)
    with pytest.raises(RuntimeError, match="order"):
        run(order[-1])
    assert not started


def test_two_actual_workers_overlap_without_network_or_models(tmp_path,monkeypatch):
    """A barrier proves concurrency. Each task must see its peer before it can exit."""
    import build_d2_colab
    import os
    root = tmp_path / "scratch"
    root.mkdir()
    helper = tmp_path/"probe.py"
    helper.write_text(
        "from pathlib import Path\nimport os,sys,time\n"
        "mine,other,flag,root=sys.argv[1:]\n"
        "assert flag=='--results-root' and os.environ['GIFT_TORCH_DEVICE']=='cuda'\n"
        "assert not any(k in os.environ for k in ('DASHSCOPE_API_KEY','OPENAI_API_KEY','QWEN_API_KEY'))\n"
        "root=Path(root)\n(root/mine).write_text(str(os.getpid()))\n"
        "limit=time.monotonic()+8\n"
        "while not (root/other).exists():\n"
        "    if time.monotonic()>limit: raise SystemExit(9)\n"
        "    time.sleep(0.03)\n", encoding="utf-8")
    pair = (sq.scope("W3")[0],sq.scope("W4")[0])
    def builder(key):
        return ([str(helper),key,pair[1-pair.index(key)]], [])
    monkeypatch.setattr(build_d2_colab,"group",builder)
    def gather(k):
        return {k:(root/k).read_bytes()} if (root/k).exists() else {}
    emitted = {}
    session = SimpleNamespace(runtime={"gpu":"Tesla T4"},done=set(),root=root,project=tmp_path,
                              gather=gather,publish=lambda k,ok,files:emitted.update(files))
    pq.prepare_pair(session,[pair],session.runtime,[],{},lambda:(10,12))(pair)
    assert set(emitted)==set(pair)==session.done
    assert len({int(pid) for pid in emitted.values()}|{os.getpid()}) == 3


def test_paired_receipt_identity(tmp_path,monkeypatch):
    runtime = sq.PILOT_RUNTIME
    p = tmp_path/"rt.json"
    p.write_text(json.dumps({"runtime":runtime}))
    monkeypatch.setattr(sq, "RUNTIME", p)

    def partial(w):
        key = sq.scope(w)[4]
        path = group(key)[1][0]+"cell.json"
        meta = dict(schema=1,label=key,complete=False,runtime=runtime,bundle_sha256=pq.BUNDLE_ID,
                    hashes={path:sha(b"{}")})
        return archive({path:b"{}",META:json.dumps(meta).encode()})
    for pair in [("W3","W3"),("W1","W3"),("W3",),("W4","W9")]:
        with pytest.raises(ValueError):
            pq.partition([],pair)
    with pytest.raises(ValueError,match="Unscheduled"):
        pq.partition([partial("W2")],("W3","W4"))
    with pytest.raises(ValueError,match="beyond next"):
        pq.partition([partial("W3")],("W3","W4"))
    for pair in pq.batches(("W3","W4"),set()):
        left,right = pair
        for a in group(left)[1]:
            for b in group(right)[1]:
                assert not a.startswith(b) and not b.startswith(a)
        assert parse_label(left)[2] == parse_label(right)[2]


def test_new_templates_are_frozen(tmp_path):
    if not (sq.FOLDER/"manifest.json").exists() or not sq.RUNTIME.exists():
        pytest.skip("Private deployment required")
    for pair in [("W3","W4"),("W5","W6")]:
        out = tmp_path/("".join(pair)+".ipynb")
        pq.build(pair,out)
        doc = json.loads(out.read_bytes())
        assert len(doc["cells"]) == 31 and not any(c.get("outputs") for c in doc["cells"])
        nodes = notebook_assignments(out)
        assert ast.literal_eval(nodes["paired_windows"]) == pair
        assert ast.literal_eval(nodes["order"]) == pq.batches(pair,set())
        assert sha(prior_bundle(out)) == pq.BUNDLE_ID
        sq.checked_snapshot(out, out)
        assert sq.extract(pair[0],out,out,tmp_path/pair[0]) == set()
        with pytest.raises(ValueError,match="not in this paired"):
            sq.extract("W2",out,out,tmp_path/"W2")
