import os

import pytest

from knowledge_distiller.files import write_atomically


def test_writes_the_file_and_leaves_no_temporary_file(tmp_path):
    write_atomically(tmp_path / "sub" / "a.md", "text")

    assert [p.name for p in (tmp_path / "sub").iterdir()] == ["a.md"]
    assert (tmp_path / "sub" / "a.md").read_text(encoding="utf-8") == "text"


def test_failing_replace_removes_the_temporary_file_and_keeps_the_error(
    tmp_path, monkeypatch
):
    def fail(source, target):
        raise PermissionError("replace denied")

    monkeypatch.setattr(os, "replace", fail)

    with pytest.raises(PermissionError, match="replace denied"):
        write_atomically(tmp_path / "a.md", "text")

    assert list(tmp_path.iterdir()) == []


def test_failing_cleanup_does_not_mask_the_original_error(tmp_path, monkeypatch):
    def fail(source, target):
        raise PermissionError("replace denied")

    def fail_unlink(self, missing_ok=False):
        raise OSError("cleanup denied")

    monkeypatch.setattr(os, "replace", fail)
    monkeypatch.setattr("pathlib.Path.unlink", fail_unlink)

    with pytest.raises(PermissionError, match="replace denied"):
        write_atomically(tmp_path / "a.md", "text")
