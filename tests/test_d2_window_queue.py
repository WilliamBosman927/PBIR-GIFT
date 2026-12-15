"""Offline verification of Colab recovery. Only mocked subprocesses and Secrets."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import d2_window_queue as queue
from build_d2_colab import Session, group, META, sha
from revision_checkpoints import archive


class FakeSession(Session):
    def __init__(self, done):
        self.root = Path("unused")
        self.project = self.root
        self.runtime = {"gpu": "Tesla T4"}
        self.done = set(done)
        self.finished = []

    def gather(self, label):
        return {}

    def publish(self, label, complete, files):
        if complete:
            self.finished.append(label)


def prepare_mock(monkeypatch, window, restored, fail=False):
    calls, children = [], []
    def lookup(name):
        calls.append(name)
        return "fake-value"

    class Process:
        def __init__(self, cmd, env, **kwargs):
            self.returncode = int(fail)
            allowed = cmd[1] == "scripts/d2_generate.py"
            assert (env.get("DASHSCOPE_API_KEY") == "fake-value") == allowed
            assert "OPENAI_API_KEY" not in env and "QWEN_API_KEY" not in env
            children.append(cmd[1])

        def poll(self):
            return self.returncode

        def communicate(self):
            return b"", None

    monkeypatch.setitem(sys.modules, "google.colab",
                        SimpleNamespace(userdata=SimpleNamespace(get=lookup)))
    monkeypatch.setattr("subprocess.Popen", Process)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "exclude-me")
    session = FakeSession(restored)
    g = dict(sys=sys, session=session, schedule=queue.scope(window),
             expected_runtime=session.runtime, restored_units=restored)
    exec(queue.driver(), g)
    return session, g["run_unit"], calls, children


@pytest.mark.parametrize("window,offset,total,sources", [
    ("W1", 4, 12, 3), ("W2", 0, 28, 6), ("W1", 13, 3, 0)])
def test_queue_scope_and_secret_lifetime(monkeypatch, capsys, window, offset, total, sources):
    tasks = queue.scope(window)
    s, dispatch, calls, children = prepare_mock(monkeypatch, window, tasks[:offset])
    for label in tasks[offset:]:
        dispatch(label)
    assert s.finished == tasks[offset:] and len(children) == total
    assert children.count("scripts/d2_generate.py") == sources
    assert calls == (["DASHSCOPE_API_KEY"] if sources else [])
    assert "fake-value" not in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="Out of order"):
        dispatch(tasks[-1])
    assert len(children) == total


def test_no_second_api_call_after_unsuccessful_process(monkeypatch):
    units = queue.scope("W1")
    s, dispatch, calls, children = prepare_mock(monkeypatch, "W1", units[:4], fail=True)
    with pytest.raises(RuntimeError, match="exited"):
        dispatch(units[4])
    with pytest.raises(RuntimeError, match="Stopped"):
        dispatch(units[4])
    assert not s.finished and len(calls) == len(children) == 1


def test_reject_foreign_runtime_or_window(tmp_path, monkeypatch):
    runtime = queue.PILOT_RUNTIME
    rt = tmp_path/"rt.json"
    rt.write_text(json.dumps({"runtime":runtime}))
    monkeypatch.setattr(queue, "RUNTIME", rt)
    def sample(label, gpu):
        name = group(label)[1][0] + "cell.json"
        meta = dict(schema=1, label=label, complete=False, runtime={**runtime,"gpu":gpu},
                    bundle_sha256=queue.BUNDLE_ID, hashes={name:sha(b"{}")})
        return archive({name:b"{}", META:json.dumps(meta).encode()})
    assert queue.validate([sample("W1_f123__source_pbir","Tesla T4")],"W1") == (set(),runtime)
    for label,gpu in [("W2_f123__source_pbir","Tesla T4"),("W1_f123__source_pbir","CPU")]:
        with pytest.raises(ValueError, match="Different window"):
            queue.validate([sample(label,gpu)],"W1")


def test_resume_uses_frozen_study_only(tmp_path):
    src = ROOT/"results/d2_w1_followup_20261212/snapshots/queue_3410269f32e54ff8.ipynb"
    if not src.is_file() or not queue.RUNTIME.is_file():
        pytest.skip("Private checkpoint required")
    template = tmp_path/"recovery.ipynb"
    queue.build("W1", template, [src])
    doc = json.loads(template.read_bytes())
    assert [c["id"] for c in doc["cells"][2:-1]] == queue.scope("W1")[4:]
    live = tmp_path/"live.ipynb"
    doc["cells"][2]["source"] = ["print('different')"]
    live.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Changed cell"):
        queue.checked_snapshot(live, template)
