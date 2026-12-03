import subprocess
from typing import Any

import pytest

from knowledge_distiller.notes import AppleNotesDigestStore
from knowledge_distiller.pipeline import Digest, DigestStoreError


def test_uses_the_configured_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        timeouts.append(kwargs["timeout"])
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    AppleNotesDigestStore("Folder", timeout_seconds=42).create(Digest("dQw4w9WgXcQ", "T", "<h1/>"))

    assert timeouts == [42]


def test_timeout_is_reported_as_digest_store_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(DigestStoreError):
        AppleNotesDigestStore("Folder", timeout_seconds=1).create(Digest("dQw4w9WgXcQ", "T", "x"))
