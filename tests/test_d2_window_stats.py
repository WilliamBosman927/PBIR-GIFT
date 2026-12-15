"""Statistics invariants on synthetic daily returns and the optional pilot archive."""
import json

import numpy as np
import pytest

from scripts.d2_window_stats import (ROOT, benchmarks, check_runtime, check_source, contrasts,
                                      holm, intake, prepared, require_interval_inputs, samples, statistics)
from scripts.d2_intervals import CONTRASTS, calculate


def test_72_hashes_cannot_include_a_baseline_or_relabel_a_block():
    files = {f"W2/paired/{source}/seed_{f}/ppo_{s}/{arm}/result.json": str((source, f, s, arm))
             for f in (42, 123, 456) for s in (11, 29, 47) for source in ("pure_gift", "pbir")
             for arm in ("zero", "direct", "matched_direct", "pbir")}
    extra = "W2/baselines/equal_weight/result.json"
    assembly = {"member_sha256": {**files, extra:"baseline"}}
    cfg = dict(bootstrap_seed=1, replicates=2, bootstrap_block=10, sensitivity=[5, 20])
    point = dict.fromkeys(CONTRASTS, 0)
    original = dict(scope="w2", verified_result_sha256=files, seed=1, replicates=2, primary_block=10,
                    point=point, intervals={str(i):point for i in (10, 5, 20)})
    require_interval_inputs(assembly, original, "W2", cfg)
    with pytest.raises(ValueError, match="settings"):
        require_interval_inputs(assembly, dict(original, primary_block=5), "W2", cfg)
    files.pop(next(iter(files)))
    files[extra] = "baseline"
    assert len(files) == 72
    with pytest.raises(ValueError, match="72 paths"):
        require_interval_inputs(assembly, original, "W2", cfg)


def test_only_equal_weight_can_be_a_cpu_receipt():
    runtime = dict(gpu="Tesla T4", python="a", packages=dict(numpy="b", torch="c"))
    row = dict(arm="zero", device="Tesla T4", python_version="a", numpy_version="b", torch_version="c",
               runtime_sha256="engine", evaluator_sha256="scoring")
    hashes = ("engine", "scoring")
    check_runtime(row, runtime, hashes)
    check_runtime(dict(row, arm="equal_weight", device="cpu"), runtime, hashes)
    for override in (dict(device="cpu"), dict(torch_version="changed"), dict(evaluator_sha256="other")):
        with pytest.raises(ValueError, match="runtime or engine"):
            check_runtime(dict(row, **override), runtime, hashes)


def test_differences_have_distinct_denominators_and_exact_decomposition():
    x = np.zeros((3, 3, 2, 4))
    x[..., 0, :] = [0, 1, 2, 5]
    x[..., 1, :] = [0, 3, 7, 9]
    z = contrasts(x)
    assert z["end_to_end"].size == 9 and z["pbir_minus_matched_direct"].size == 18
    assert np.all(z["end_to_end"] == 8)
    assert np.all(z["source_effect"] == 3)
    assert np.all(z["pbir_minus_direct"].mean(axis=2) == 5)
    assert np.all(z["pure_gift_pbir_minus_matched_direct"] == 3)
    assert np.all(z["pbir_pbir_minus_matched_direct"] == 2)
    with pytest.raises(ValueError):
        contrasts(x[:2])


def test_repeated_policies_do_not_manufacture_precision():
    history = np.sin(np.arange(30)) * .01
    x = np.broadcast_to(history, (3, 3, 2, 4, 30)).copy()
    point, boot = samples(x, 5, 120, 34)
    for k in point:
        assert np.all(point[k] == 0) and np.all(boot[k] == 0)
    with pytest.raises(ValueError):
        samples(x, 40, 30, 78)
    x[1, 1, 1, 1, 1] = np.nan
    with pytest.raises(ValueError):
        samples(x, 5, 12, 1)


def test_recomputed_intervals_and_holm():
    rng = np.random.default_rng(42)
    cube = rng.normal(.0003, .01, (3, 3, 2, 4, 41))
    d = {k: [] for k in CONTRASTS}
    for f in range(3):
        for s in range(3):
            d["end_to_end"].append([cube[f,s,1,3], cube[f,s,0,1]])
            for src in range(2):
                for name, arm in zip(CONTRASTS[1:], [0, 2]):
                    d[name].append([cube[f,s,src,3], cube[f,s,src,arm]])
    fixed = dict(intervals={})
    for length in (5, 10, 20):
        point, ci = calculate([{k:np.stack(x) for k,x in d.items()}], length, 35, 8)
        fixed["point"] = dict(zip(CONTRASTS, point))
        fixed["intervals"][str(length)] = dict(zip(CONTRASTS, ci.tolist()))
    cfg = dict(replicates=35, bootstrap_seed=8, bootstrap_block=10, sensitivity=[5,20])
    result = statistics(cube, cfg, fixed)
    for k in CONTRASTS:
        assert result[k]["mean"] == pytest.approx(fixed["point"][k])
        assert 0 < result[k]["p"] <= result[k]["holm"] <= 1
    np.testing.assert_allclose(holm([.07, .01, .02]), [.07, .03, .04])
    fixed["point"]["end_to_end"] += .01
    with pytest.raises(AssertionError):
        statistics(cube, cfg, fixed)


def test_existing_pilot_has_provenance_but_is_not_a_full_window():
    pilot = ROOT/"results/d2_w1_paired_20261212/analysis_input"
    if not (pilot/"assembly.json").is_file():
        pytest.skip("Private pilot not present")
    r = json.loads((pilot/"assembly.json").read_bytes())["runtime"]
    spec = prepared("W1")
    assert len(benchmarks(pilot, spec, r)) == 8
    for source in ("pure_gift", "pbir"):
        row, ids = check_source(pilot, spec, source, 42, r)
        assert row["responses"] == len(ids) == 20
        assert row["trained"] + row["invalid_code"] + row["skipped_rules"] == 15
    with pytest.raises(ValueError, match="complete verified window"):
        intake(pilot, "W1")
