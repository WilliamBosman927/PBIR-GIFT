import base64
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_revision_colab import notebook, prior_bundle, recover
from revision_checkpoints import ARMS, archive, arm_dirs, digest, export_name, merge, pack, verify


def test_revision_notebook_resume_and_recovery(tmp_path):
    # Miniature artificial run records for the checkpoint format only.
    plan = {"holdout": [["portfolio_5stocks", "W1", "pure_gift", 11, "holdout_A"]]}
    bundle = archive({"revision_plan.json": json.dumps(plan).encode()})
    sha = digest(bundle)
    runtime = {"device": "test", "python": "test", "packages": {"torch": "test"}}
    meta = dict(schema=1, study="holdout", batch=1, bundle_sha256=sha, runtime=runtime)
    marker, folders = arm_dirs(plan, "holdout", 1)
    files = {marker: b""}
    for arm, folder in zip(ARMS, folders):
        row = dict(dataset="portfolio_5stocks", window="W1", source_method="pure_gift", ppo_seed=11,
                   arm=arm, function_seed=42, score_source="generated", target="holdout_A",
                   ppo={"max_episodes": 50}, observation_splits={}, device="test", python_version="test",
                   torch_version="test", fingerprint=digest(arm.encode()))
        items = {"result.json": json.dumps(row).encode(), "resolved_config.yaml": b"{}",
                 "learning_curve.json": b"{}"}
        items["completed.json"] = json.dumps({"fingerprint": row["fingerprint"],
                                              "hashes": {k: digest(v) for k, v in items.items()}}).encode()
        files.update({f"{folder}/{k}": v for k, v in items.items()})
    merge(files, tmp_path)
    data = pack(tmp_path, plan, meta)
    name = export_name("holdout", 1)
    checkpoint = tmp_path / name
    checkpoint.write_bytes(data)
    nb = notebook("holdout", plan, bundle, {})
    receipt = dict(name=name, runs=4, size=len(data), sha256=digest(data), chunk="holdout_1")
    nb["cells"][2]["outputs"] = [
        {"output_type": "stream", "text": ["PBIR_CHECKPOINT_V1 " + json.dumps(receipt)]},
        {"output_type": "display_data", "data": {"text/html": [
            f'<a download="{name}" href="data:application/zip;base64,{base64.b64encode(data).decode()}">ZIP</a>']}}]
    saved = tmp_path / "saved.ipynb"
    saved.write_text(json.dumps(nb), encoding="utf-8")
    assert prior_bundle(saved) == bundle
    archives, restored = recover([saved, checkpoint], plan, sha)
    assert archives == {name: data}
    assert all(restored[k] == v for k, v in files.items())
    resumed = notebook("holdout", plan, bundle, archives, pending_only=True)
    assert [c["id"] for c in resumed["cells"]] == ["instructions", "setup", "holdout-report"]
    resumed_path = tmp_path / "resumed.ipynb"
    resumed_path.write_text(json.dumps(resumed), encoding="utf-8")
    assert recover([resumed_path], plan, sha) == (archives, restored)
    verify(data, plan, sha)
    with pytest.raises(ValueError, match="package"):
        verify(data, plan, "0" * 64)
    with ZipFile(io.BytesIO(data)) as z:
        amended = {n: z.read(n) for n in z.namelist()}
    with pytest.raises(ValueError, match="entries"):
        verify(archive(dict(amended, **{"../unsafe": b"bad"})), plan, sha)
    amended[folders[0] + "/learning_curve.json"] = b"changed"
    with pytest.raises(ValueError, match="receipt"):
        verify(archive(amended), plan, sha)
    with pytest.raises(ValueError, match="Conflicting"):
        merge({marker: b"corrupt"}, tmp_path)
