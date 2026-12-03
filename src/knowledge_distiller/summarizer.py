"""Summarizer backed by `claude -p`, using the owner's Claude subscription (ADR-0001)."""

import json
import subprocess
import tempfile

from knowledge_distiller.pipeline import SummarizerError, VideoMetadata

TIMEOUT_SECONDS = 30 * 60


def _schema(min_key_points: int, max_key_points: int) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "key_points": {
                "type": "array",
                "minItems": min_key_points,
                "maxItems": max_key_points,
                "items": {
                    "type": "object",
                    "properties": {"start": {"type": "string"}, "text": {"type": "string"}},
                    "required": ["start", "text"],
                },
            },
        },
        "required": ["summary", "key_points"],
    }


def _prompt(
    metadata: VideoMetadata, transcript: str, min_key_points: int, max_key_points: int
) -> str:
    return f"""\
Du erhältst das Transcript eines YouTube-Videos als Markdown. Jeder Absatz beginnt mit einem
Zeitstempel im Format [mm:ss] oder [h:mm:ss].

Erstelle daraus, immer auf Deutsch, unabhängig von der Sprache des Videos:
- "summary": zwei bis drei Sätze, worum es im Video geht und was seine Kernaussage ist.
- "key_points": die {min_key_points} bis {max_key_points} wichtigsten Aussagen des Videos in
  der Reihenfolge, in der sie vorkommen. Jede mit "text" (ein bis zwei Sätze) und "start":
  dem Zeitstempel des Absatzes, in dem die Aussage gemacht wird, exakt wie im Transcript
  angegeben, aber ohne eckige Klammern.

Antworte ausschließlich mit dem JSON-Objekt.

Video: {metadata.title}
Kanal: {metadata.channel}

{transcript}"""


class ClaudeSummarizer:
    def __init__(self, min_key_points: int, max_key_points: int) -> None:
        self._min_key_points = min_key_points
        self._max_key_points = max_key_points

    def summarize(self, metadata: VideoMetadata, transcript: str) -> str:
        command = [
            "claude",
            "-p",
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(_schema(self._min_key_points, self._max_key_points)),
            "--no-session-persistence",
            "--tools",
            "",
        ]
        with tempfile.TemporaryDirectory() as neutral_cwd:
            try:
                completed = subprocess.run(
                    command,
                    input=_prompt(metadata, transcript, self._min_key_points, self._max_key_points),
                    capture_output=True,
                    text=True,
                    cwd=neutral_cwd,
                    timeout=TIMEOUT_SECONDS,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                raise SummarizerError(f"could not run claude: {error}") from error
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()[:500]
            raise SummarizerError(f"claude exited with status {completed.returncode}: {detail}")
        return _result_text(completed.stdout)


def _result_text(stdout: str) -> str:
    try:
        envelope = json.loads(stdout)
    except json.JSONDecodeError as error:
        raise SummarizerError(f"claude returned no JSON envelope ({error})") from error
    if not isinstance(envelope, dict) or envelope.get("is_error"):
        raise SummarizerError(f"claude reported an error: {str(envelope)[:500]}")
    structured = envelope.get("structured_output")
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    result = envelope.get("result")
    if not isinstance(result, str):
        raise SummarizerError("claude returned no result")
    return result
