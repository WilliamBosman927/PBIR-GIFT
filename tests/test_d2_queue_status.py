"""Verify the distinction between receipt counts and wall clock estimates."""
import pytest
from scripts import d2_queue_status as qs


def test_only_acknowledged_timings_count():
    one, two = qs.scope("W2")[:2]
    plan = {one:(one,),two:(two,)}
    times = qs.elapsed([f"QUEUE_BEGIN {one} 2026-10-25T13:11:10+00:00",
                        f"QUEUE_DONE {one} 2026-10-25T13:11:26+00:00 1 / 28",
                        f"QUEUE_BEGIN {two} 2026-10-25T13:11:26+00:00",
                        f"QUEUE_DONE {two} 2026-10-25T13:11:42+00:00 2 / 28"],plan,{one})
    assert len(times["jobs"])==1 and times["jobs"][0]["seconds"]==16
    assert times["logged_end_missing_receipt"] == [two]
    projection = qs.forecast(list(plan.values()),{one},times["jobs"])
    assert projection["seconds_from_anchor"]==16
    assert qs.forecast(list(plan.values())+[(qs.scope("W2")[4],)],{one},times["jobs"]) is None
    assert qs.forecast([(one,two)],set(),times["jobs"]) is None
    with pytest.raises(ValueError,match="foreign"):
        qs.elapsed([f"QUEUE_BEGIN {one} 2026-10-25T13:11:26+00:00"],{},set())


def test_pair_throughput_excludes_serial_fallback_and_incomplete_work():
    a,b = qs.scope("W3")[:2]
    c,d = qs.scope("W4")[:2]
    rows = [f"PAIR_START {a} {c} workers 2 free_GiB_RAM_GPU 10 11",
            f"PAIR_DONE {a} {c} elapsed_s 25.0",
            f"PAIR_START {b} {d} workers 1 free_GiB_RAM_GPU 4 11",
            f"PAIR_DONE {b} {d} elapsed_s 63.0"]
    schedule = {a:(a,c),b:(b,d),c:(a,c),d:(b,d)}
    log = qs.elapsed(rows,schedule,{a,b,c,d})
    assert len(log["pairs"])==2
    assert not qs.elapsed(rows,schedule,{a,d})["pairs"]
    res = qs.comparison({**log,"windows":["W3","W4"]},{"windows":["W2"],
        "jobs":[dict(label=n,seconds=20) for n in qs.scope("W2")[:2]]})
    assert res["overall"]==dict(n=1,serial_proxy_s=40,paired_s=25,speed_ratio=1.6)


def test_private_w2_snapshot_if_present():
    folder = qs.ROOT/"results/d2_w2_20261214/snapshots"
    template = qs.ROOT/"output/PBIR_D2_T4_followup_20261212_private/PBIR_D2_W2_AllSeeds_T4_20261213.ipynb"
    path = folder/"W2_live_65de12fbc1d7e7fd.ipynb"
    if not template.is_file() or not path.is_file():
        pytest.skip("Private inputs required")
    output = qs.inspect_queue(template,path)
    assert output["windows"]["W2"]["four_arm_paths"]==12
    assert output["windows"]["W2"]["partial_candidates"]==5
    assert not output["queue_finished"] and len(output["jobs"])==8


def test_mixed_seed_throughput_uses_median_and_only_completed_pairs():
    a,b,c=[qs.scope("W2")[i] for i in (4,8,12)]
    left,right=qs.scope("W2")[16],qs.scope("W4")[4]
    jobs=[dict(label=k,seconds=v) for k,v in zip((a,b,c),(8,10,22))]
    ref=dict(windows=["W2"],jobs=jobs)
    sample=dict(windows=["W2","W3","W4"],pairs=[
        dict(labels=[left,right],workers=2,seconds=12.5),
        dict(labels=[a,b],workers=1,seconds=20),
        dict(labels=[c],workers=1,seconds=22)])
    assert qs.comparison(sample,ref)=={}
    got=qs.throughput_by_kind(sample,ref)
    assert got["all"]==got["source+source"]==dict(n=1,proxy_s=20,actual_s=12.5,ratio=1.6)
