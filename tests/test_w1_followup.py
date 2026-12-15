"""Local consistency checks. No model, Drive, or training jobs are called."""
from pathlib import Path
import json
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import d2_w1_queue as q
from assemble_d2_batches import expected_units
from scripts.d2_study import PLAN
from scripts.d2_intervals import load
from revision_checkpoints import archive
from build_d2_colab import META, sha, group

plan=json.loads(PLAN.read_bytes())


def test_single_window_deliberately_excludes_other_windows():
    first=expected_units(plan,"launch")
    full=expected_units(plan,"full")
    w1=expected_units(plan,"w1")
    assert first < w1 < full
    assert set(q.UNITS)==w1-first
    assert len(first)==12 and len(w1)==28 and len(full)==168
    with pytest.raises(ValueError): expected_units(plan,"unknown")


def test_split_separates_seeds_and_rejects_unrelated_checkpoint(tmp_path,monkeypatch):
    mt=tmp_path/"assembly.json"
    rt={"gpu":"Tesla T4"}
    mt.write_text(json.dumps({"runtime":rt}))
    monkeypatch.setattr(q,"RUNTIME",mt)
    def sample(name,content=b"{}"):
        key=group(name)[1][0]+"cell.json"
        meta=dict(schema=1,label=name,complete=False,bundle_sha256="test",runtime=rt,
                  hashes={key:sha(content)})
        return archive({key:content,META:json.dumps(meta).encode()})
    a,b=sample(q.UNITS[0]),sample(q.UNITS[8])
    assert q.split_receipts([a,b],"test",tmp_path)==set()
    assert len(list((tmp_path/"f123/runs/receipts").glob("*.zip")))==1
    assert len(list((tmp_path/"f456/runs/receipts").glob("*.zip")))==1
    with pytest.raises(ValueError,match="unrelated"):
        q.split_receipts([sample("W3_f123__source_pbir")],"test",tmp_path)
    with pytest.raises(ValueError,match="Conflicting"):
        q.split_receipts([a,sample(q.UNITS[0],b"changed")],"test",tmp_path)
    mt.write_text(json.dumps({"runtime":{"gpu":"other"}}))
    with pytest.raises(ValueError,match="Runtime"):
        q.split_receipts([a],"test")


def test_queue_does_not_rerun_baselines_or_repeat_api_errors(tmp_path):
    folder=ROOT/"output/PBIR_D2_T4_followup_20261212_private"
    if not (folder/"manifest.json").is_file():
        pytest.skip("Requires private followup inputs")
    dest=tmp_path/"q.ipynb"
    q.build(folder,dest,[],None)
    cells=json.loads(dest.read_bytes())["cells"]
    class Mock:
        runtime=json.loads(q.RUNTIME.read_bytes())["runtime"]
        secret_unavailable=False
        def __init__(self):
            self.done=set()
            self.order=[]
        def run(self,u):
            self.order.append(u)
            self.done.add(u)
    s=Mock()
    g={"session":s}
    # Only test the queue wrapper. Never evaluate the Colab setup or the packaged input.
    wrapper="expected_runtime = "+"".join(cells[1]["source"]).split("expected_runtime = ",1)[1]
    exec(wrapper,g)
    for c in cells[2:]:
        exec("".join(c["source"]),g)
    assert s.order==q.UNITS
    assert not any("baseline" in u or "f42_" in u for u in s.order)
    called=[]
    def fail(u):
        called.append(u)
        raise RuntimeError("model request failed")
    s.run=fail
    with pytest.raises(RuntimeError,match="request failed"):
        g["run_unit"](q.UNITS[0])
    assert called==[q.UNITS[0]]


def test_incomplete_first_batch_cannot_be_reported_as_whole_w1():
    inputs=ROOT/"results/d2_w1_paired_20261212/analysis_input"
    if not inputs.is_dir():pytest.skip("Requires verified private pilot")
    with pytest.raises(FileNotFoundError,match="seed_123"):
        load(inputs,"w1")
