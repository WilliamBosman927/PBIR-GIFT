"""Offline matrix tests for private Colab batches. No Drive, GPU or model required."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import build_d2_colab as colab
from scripts.d2_run import jobs
from scripts.d2_study import PLAN
from revision_checkpoints import archive


def test_colab_labels_cover_the_cli_design_exactly_once():
    plan = json.loads(PLAN.read_bytes())
    actual = []
    all_labels = []
    for window in plan["windows"]:
        for seed in plan["function_seeds"]:
            labels = colab.labels(window, seed)
            for label in labels:
                command, folders = colab.group(label)
                assert folders
                assert command[command.index("--window")+1] == window
                actual.append(tuple([Path(command[0]).name, *command[1:]]))
                assert colab.parse_label(label)[:2] == (window, seed)
                all_labels.append(label)
    expected = [tuple(cmd[:-2]) for kind, cmd in jobs("full", Path("root")) if kind != "report"]
    assert len(set(all_labels)) == len(all_labels) == len(expected) == 168
    assert sorted(actual) == sorted(expected)
    assert colab.labels("W1", 42) == colab.labels()
    assert "source_pure_gift" in colab.labels()


def test_wrong_seed_or_window_rejected_even_with_valid_zip():
    label = next(x for x in colab.labels("W3", 456) if x.endswith("source_pbir"))
    correct = "generation/W3/pbir/seed_456/round_01/response_1.json"
    def build(name):
        data = b"{}"
        meta = dict(schema=1,label=label,complete=False,bundle_sha256="fake",hashes={name:colab.sha(data)})
        return archive({name:data, colab.META:json.dumps(meta).encode()})
    assert colab.checkpoint(build(correct), "fake")[0]["label"] == label
    for p in (correct.replace("W3","W2"), correct.replace("456","123"), correct.replace("pbir","pure_gift")):
        with pytest.raises(ValueError):
            colab.checkpoint(build(p), "fake")
    with pytest.raises(ValueError):
        colab.group("W1_f42__source_pbir")
    with pytest.raises(ValueError):
        colab.labels("W7", 42)
    with pytest.raises(ValueError):
        colab.labels("W2", 10)


def test_seed_42_alone_schedules_shared_baselines():
    for w in ("W1", "W4"):
        base = next(k for k in colab.labels(w,42) if k.endswith("traditional"))
        assert colab.admissible(base, f"{w}/traditional/sma/deterministic.json")
        assert not colab.admissible(base, "W3/traditional/sma/deterministic.json")
        for seed in (123,456):
            assert len(colab.labels(w, seed)) == 8
            assert not any("baseline" in s or "traditional" in s for s in colab.labels(w, seed))


def test_colab_protects_against_running_arms_from_another_seed(capsys):
    s = object.__new__(colab.Session)
    s.done = {"source_pbir"}
    requested = next(k for k in colab.labels("W1",123) if k.endswith("arms_pbir_11"))
    s.run(requested)
    assert "D2_PENDING" in capsys.readouterr().out
