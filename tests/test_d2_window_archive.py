"""Portable result evidence must preserve SHA identities and link targets."""
import json
import posixpath
import re

import pytest
from scripts import d2_window_archive as a


def test_reject_changed_manifest_and_secret_like_material():
    raw = a.pack({"readout/a.md":b"original"})
    assert a.unpack(raw) == {"readout/a.md":b"original"}
    entries = a.members(raw)
    entries["readout/a.md"] = b"modified"
    with pytest.raises(ValueError,match="inventory"):
        a.unpack(a.archive(entries))
    for path, content in [("../bad", b""), ("copy", b"sk-"+b"x"*40), (a.MANIFEST,b"{}")]:
        with pytest.raises(ValueError):
            a.pack({path:content})


def test_private_w1_final_receipts_when_present():
    folder = a.ROOT / "results/d2_w1_followup_20261212"
    if not (folder/"readout/cash-check.json").is_file():
        pytest.skip("Private finalized W1 readout required")
    blob, report = a.make(folder, "W1")
    assert report["completed"] == 28
    docs = a.unpack(blob)
    archived_names = set(a.members(blob))
    info = json.loads(docs["analysis_input/assembly.json"])
    assert report["evidence_files"] == len(info["member_sha256"])
    for key in docs:
        if not key.endswith(".md"):
            continue
        for ref in re.findall(r"\]\(([^)]+)\)",docs[key].decode()):
            assert posixpath.normpath(posixpath.join(posixpath.dirname(key),ref)) in archived_names
    name = next(k for k in docs if k.startswith("receipts/"))
    docs[name] += b"changed"
    with pytest.raises(ValueError,match="Receipt identity"):
        a.verify(a.pack(docs),"W1")
