"""An already running T4 may be reused only after the preceding section is archived."""
import copy

import pytest
from scripts import d2_queue_sections as sq


def test_split_preserves_prior_outputs_and_rejects_edits(tmp_path,monkeypatch):
    def cell(name, text):
        return dict(id=name, cell_type="code", metadata={"id":name},
                    execution_count=None, source=[text], outputs=[])
    old = cell("previous", "print('prior')")
    old["outputs"] = [dict(text=["verified"], output_type="stream", name="stdout")]
    new = cell("setup", "print('test')")
    parent, source, combo = [tmp_path/f"{k}.ipynb" for k in ("old","template","both")]
    sq.dump(dict(cells=[old]),parent)
    sq.dump(dict(cells=[new]),source)
    next_ = copy.deepcopy(new)
    next_["id"] = next_["metadata"]["id"] = "w2_setup"
    monkeypatch.setattr(sq, "alias", lambda *a: [next_])
    monkeypatch.setattr(sq, "checked_snapshot", lambda *a: None)
    monkeypatch.setattr(sq, "collect", lambda *a: [])
    monkeypatch.setattr(sq, "validate", lambda *a: None)
    results = copy.deepcopy(next_)
    results["outputs"] = [dict(text=["new"], output_type="stream", name="stdout")]
    sq.dump(dict(cells=[old,results]),combo)
    out = tmp_path/"new.ipynb"
    sq.split(parent, combo, source, "W2", out)
    assert sq.read(out)["cells"] == [dict(new,outputs=results["outputs"])]
    for mode, msg in (("outputs","earlier section"),("code","Appended code")):
        bad = tmp_path/f"{mode}.ipynb"
        seq = sq.read(combo)
        if mode == "outputs":
            seq["cells"][0]["outputs"] = []
        else:
            seq["cells"][1]["source"] = ["wrong()"]
        sq.dump(seq,bad)
        with pytest.raises(ValueError, match=msg):
            sq.split(parent, bad, source, "W2", tmp_path/"bad.ipynb")
    assert not (tmp_path/"bad.ipynb").exists()


def test_real_fresh_w2_bundle_and_wrong_window():
    template = sq.ROOT/"output/PBIR_D2_T4_followup_20261212_private/PBIR_D2_W2_AllSeeds_T4_20261213.ipynb"
    if not template.is_file():
        pytest.skip("Private template required")
    cells = sq.alias(template,"W2")
    assert len(cells)==31
    assert [sq.identity(c)[0] for c in cells[2:-1]] == sq.scope("W2")
    with pytest.raises(ValueError, match="complete fresh window"):
        sq.alias(template,"W3")


def test_reject_same_legacy_id_or_ambiguous_cell(tmp_path):
    x = dict(id="abc", metadata={}, cell_type="code", source=["x"])
    with pytest.raises(ValueError, match="repeated"):
        sq.dump(dict(cells=[x,x]),tmp_path/"repeat.ipynb")
    with pytest.raises(ValueError, match="ambiguous"):
        sq.identity(dict(x, metadata={"id":"different"}))


def test_paired_section_roundtrip_and_incomplete_predecessor(tmp_path):
    from d2_window_queue import FOLDER, RUNTIME, build
    from d2_parallel_queue import build as build_pair
    if not (FOLDER/"manifest.json").is_file() or not RUNTIME.is_file():
        pytest.skip("Private input required")
    before = tmp_path/"original.ipynb"
    build("W2", before, [])
    pair = tmp_path/"two.ipynb"
    build_pair(("W3","W4"), pair)
    with pytest.raises(ValueError, match="Preceding queue incomplete"):
        sq.append(before,before,before,pair,"W3W4",tmp_path/"skip.ipynb")
    combined = sq.read(before)
    combined["cells"].extend(sq.alias(pair, "W3W4"))
    joined = tmp_path/"joined.ipynb"
    sq.dump(combined,joined)
    result = tmp_path/"result.ipynb"
    sq.split(before,joined,pair,"W3W4",result)
    assert result.read_bytes() == pair.read_bytes()
    forged = sq.read(joined)
    forged["cells"][-3]["source"] = ["print(123)"]
    other = tmp_path/"bad.ipynb"
    sq.dump(forged,other)
    with pytest.raises(ValueError,match="Appended code"):
        sq.split(before,other,pair,"W3W4",tmp_path/"unsafe.ipynb")
    with pytest.raises(ValueError,match="frozen paired"):
        sq.alias(pair,"W5W6")
