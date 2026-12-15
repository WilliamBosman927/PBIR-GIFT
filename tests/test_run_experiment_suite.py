from itertools import product
from pathlib import Path

import pytest

import run_experiment_suite as suite


@pytest.fixture
def dispatch(monkeypatch):
    """Parse the real replay arguments without creating models or running PPO."""
    calls = []
    summaries = []

    def record(argv):
        calls.append(suite.replay.arguments(argv))
        return 0

    def summarize(scope, root, options):
        summaries.append((scope, Path(root)))
        return 0

    monkeypatch.setattr(suite.replay, "main", record)
    monkeypatch.setattr(suite, "summarize", summarize)
    return calls, summaries


def test_check_validates_the_full_matrix_without_training(dispatch, tmp_path):
    calls, summaries = dispatch
    assert suite.main(["check", "--results-dir", str(tmp_path / "results")]) in (None, 0)
    expected = set(product(
        ("portfolio_5stocks", "portfolio_5stocks2"),
        (f"W{i}" for i in range(1, 7)),
    ))
    assert len(calls) == len(expected)
    assert {(call.dataset, call.window) for call in calls} == expected
    assert all(call.dry_run for call in calls)
    assert all(call.function_seeds == [42, 123, 456] for call in calls)
    assert all(call.ppo_seeds == [11, 29, 47] for call in calls)
    assert not summaries


def test_pilot_runs_reusable_conditions_and_full_matrix(dispatch, tmp_path):
    calls, summaries = dispatch
    output = str(tmp_path / "formal")
    assert suite.main(["pilot", "--results-dir", output]) in (None, 0)
    assert len(calls) == 1
    pilot = calls.pop()
    assert (pilot.dataset, pilot.window, pilot.function_seeds) == ("portfolio_5stocks", "W1", [42])
    assert pilot.ppo_seeds == [11, 29, 47]
    assert set(pilot.arms) == {"zero", "direct", "matched_direct", "pbir"}
    assert set(pilot.source_methods) == {"pbir", "pure_gift"}
    assert pilot.episodes in (None, 50)
    assert not pilot.dry_run

    assert suite.main(["full", "--results-dir", output]) in (None, 0)
    same_cell, = (call for call in calls if (call.dataset, call.window) == (pilot.dataset, pilot.window))
    assert same_cell.function_seeds == [42, 123, 456]
    # Enlarging the function-seed selection must preserve every other replay
    # setting, including the results path, for the original 24 runs.
    assert {k: v for k, v in vars(pilot).items() if k != "function_seeds"} == {
        k: v for k, v in vars(same_cell).items() if k != "function_seeds"
    }
    assert len(calls) == 12
    assert sum(len(c.function_seeds) * len(c.source_methods) * len(c.ppo_seeds)
               * len(c.arms) for c in calls) == 864
    assert [scope for scope, _ in summaries] == ["pilot", "full"]


def test_default_smoke_uses_separate_output_and_short_budget(dispatch):
    calls, _ = dispatch
    assert suite.main(["smoke"]) in (None, 0)
    smoke, = calls
    calls.clear()
    assert suite.main(["pilot"]) in (None, 0)
    pilot, = calls
    assert smoke.results_dir != pilot.results_dir
    assert smoke.episodes == 1
    assert smoke.every_episodes == 1
    assert len(smoke.function_seeds) == len(smoke.ppo_seeds) == 1
    assert set(smoke.source_methods) == set(pilot.source_methods)
    assert set(smoke.arms) == set(pilot.arms)


def test_report_summarizes_selected_scope_without_launching_ppo(dispatch, tmp_path):
    calls, summaries = dispatch
    root = tmp_path / "finished"
    assert suite.main(["report", "--scope", "pilot", "--results-dir", str(root)]) in (None, 0)
    assert not calls
    assert summaries == [("pilot", root)]


def test_failed_cell_stops_remaining_cells_and_summary(dispatch, monkeypatch, tmp_path):
    calls, summaries = dispatch

    def fail(argv):
        calls.append(suite.replay.arguments(argv))
        raise RuntimeError("failed replay")

    monkeypatch.setattr(suite.replay, "main", fail)
    try:
        status = suite.main(["full", "--results-dir", str(tmp_path / "failed")])
    except (RuntimeError, SystemExit):
        pass
    else:
        assert status not in (None, 0)
    assert len(calls) == 1
    assert not summaries


@pytest.mark.parametrize("missing_receipts", [True, False])
def test_report_rejects_entire_absent_function_group(monkeypatch, tmp_path, missing_receipts):
    """A valid complete direct-source result alone cannot stand for the smoke matrix."""
    cell = tmp_path / "config_W1" / "portfolio_5stocks" / "W1" / "seed_42"
    for source in suite.replay.SOURCES:
        if source == "pbir" and missing_receipts:
            continue
        for arm in suite.replay.ARMS:
            folder = cell / source / "generated" / "ppo_11" / arm
            folder.mkdir(parents=True)
            (folder / "completed.json").touch()

    def only_direct_source(*args, **kwargs):
        if missing_receipts:
            pytest.fail("A missing receipt must be detected before inspecting run contents")
        return {"function_groups": [{"condition": {
            "target": "config_W1", "dataset": "portfolio_5stocks", "window": "W1",
            "function_seed": 42, "source_method": "pure_gift", "score_source": "generated",
            "base_config_sha256": suite.file_sha256(suite.base_config_path("portfolio_5stocks", "W1")),
            "transaction_cost": 0.001, "turnover_basis": "previous_target", "ppo": {"max_episodes": 1},
        }}]}

    monkeypatch.setattr(suite, "analyze", only_direct_source)
    msg = "completion receipt" if missing_receipts else "Missing expected function groups"
    with pytest.raises(ValueError, match=msg):
        suite.main(["report", "--scope", "smoke", "--results-dir", str(tmp_path), "--transaction-cost", "0.001"])
    assert not (tmp_path / "suite_smoke_summary.json").exists()
