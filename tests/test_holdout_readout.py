from hashlib import sha256

import pytest

from summarize_revision_holdout import verify_yaml_digest


@pytest.mark.parametrize("stored_eol", [b"\n", b"\r\n"])
@pytest.mark.parametrize("checkout_eol", [b"\n", b"\r\n"])
def test_local_yaml_matches_original_across_git_line_endings(tmp_path, stored_eol, checkout_eol):
    text = b"experiment:\n  max_episodes: 50\n"
    original = sha256(text.replace(b"\n", stored_eol)).hexdigest()
    config = tmp_path / "holdout_A.yaml"
    config.write_bytes(text.replace(b"\n", checkout_eol))
    assert verify_yaml_digest(config, original) == original


@pytest.mark.parametrize("change", [b"x: 51\n", b"x:  50\n", b"x: 50 # note\n",
                                     b"x: 50", b"\xef\xbb\xbfx: 50\n", b"x: 50\r", b"x: 50\r\r\n"])
def test_local_yaml_rejects_changes_beyond_lf_crlf(tmp_path, change):
    original = sha256(b"x: 50\r\n").hexdigest()
    config = tmp_path / "holdout_B.yaml"
    config.write_bytes(change)
    with pytest.raises(ValueError, match="frozen YAML"):
        verify_yaml_digest(config, original)
