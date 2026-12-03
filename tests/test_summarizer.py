import json
import subprocess
from typing import Any

import pytest

from knowledge_distiller.pipeline import VideoMetadata
from knowledge_distiller.summarizer import ClaudeSummarizer


def test_prompt_and_json_schema_use_the_configured_key_point_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs["input"]))
        return subprocess.CompletedProcess(command, 0, stdout='{"result": "{}"}', stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    metadata = VideoMetadata("dQw4w9WgXcQ", "Title", "Channel", 600, "en", [])

    ClaudeSummarizer(min_key_points=3, max_key_points=4).summarize(metadata, "[00:00] Hi.")

    [(command, prompt)] = calls
    schema = json.loads(command[command.index("--json-schema") + 1])
    assert schema["properties"]["key_points"]["minItems"] == 3
    assert schema["properties"]["key_points"]["maxItems"] == 4
    assert "die 3 bis 4 wichtigsten Aussagen" in prompt
