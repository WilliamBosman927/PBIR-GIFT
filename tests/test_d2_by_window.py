"""Local checks only. Never train policies or call a provider."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import verify_d2_window as intake
from assemble_d2_batches import expected_units
from build_d2_colab import labels
from scripts import d2_intervals as blocks
from scripts.d2_study import PLAN


@pytest.mark.parametrize("i", range(1, 7))
def test_exact_window_scope(i, tmp_path, monkeypatch):
    p = json.loads(PLAN.read_bytes())
    before = copy.deepcopy(p)
    w = f"W{i}"
    scoped = blocks.scope_plan(p, w.lower())
    assert scoped["windows"] == [w]
    assert scoped["function_seeds"] == [42, 123, 456]
    assert scoped["ppo_seeds"] == [11, 29, 47]
    expected = {u for s in p["function_seeds"] for u in labels(w, s)}
    assert len(expected) == 28 and expected_units(p, w.lower()) == expected
    assert before == p
    if not (ROOT / p["input_dir"] / "portfolio_historical_d2.pkl").is_file():
        # A code-only checkout can still test the first requested receipt path.
        monkeypatch.setattr(blocks, "prepared", lambda name: {"scored_dates": [name]})
    with pytest.raises(FileNotFoundError) as missing:
        blocks.load(tmp_path, w.lower())
    assert Path(missing.value.filename).relative_to(tmp_path).parts[:2] == (w, "paired")


def test_scopes_keep_pilot_separate():
    p = json.loads(PLAN.read_bytes())
    assert len(expected_units(p, "launch")) == 12
    assert expected_units(p, "launch") < expected_units(p, "w1")
    assert len(expected_units(p, "full")) == 6 * 28
    for typo in ("w7", "W2", "", "../../"):
        with pytest.raises(ValueError):
            blocks.scope_plan(p, typo)


def test_partial_queue_never_advances_to_assembly(monkeypatch, tmp_path):
    monkeypatch.setattr(intake, "extract", lambda *args: set(intake.scope("W2")[:-1]))
    monkeypatch.setattr(intake, "assemble", lambda *args: pytest.fail("Premature report"))
    assert not intake.verify("W2", tmp_path / "template", tmp_path / "snapshot", tmp_path)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError, match="verify_w1"):
        intake.verify("W1", tmp_path / "template", tmp_path / "snapshot", tmp_path)


def test_synchronised_blocks_do_not_resample_each_arm_separately():
    r = np.array([0.003, -0.008, 0.0001, 0.004, -0.01, 0.005])
    same = np.stack([r, r])[None, :, :]
    window = {label: np.repeat(same, 2 if j else 1, axis=0)
              for j, label in enumerate(blocks.CONTRASTS)}
    points, ci = blocks.calculate([window, window], 3, 56, 78)
    assert np.all(points == 0) and np.all(ci == 0)


def test_w2_deployment_is_only_a_template(tmp_path):
    original = ROOT / "output/PBIR_D2_T4_followup_20261212_private/PBIR_D2_W2_AllSeeds_T4_20261213.ipynb"
    if not original.is_file():
        pytest.skip("Private template not included")
    assert not intake.verify("W2", original, original, tmp_path)
    assert not (tmp_path / "batch_index.json").exists()
    assert not (tmp_path / "analysis_input").exists()
