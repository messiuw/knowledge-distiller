"""Summarizer adapter: narrow interface plus the `claude -p` implementation."""

import json
import re
import subprocess
from typing import Any, Protocol

from knowledge_distiller.models import Segment, VideoMetadata
from knowledge_distiller.transcript import group_into_paragraphs

_TIMEOUT_SECONDS = 900
_CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n(.*?)\n?```\s*$", re.DOTALL)


class SummarizerError(Exception):
    """The Summarizer could not produce any output."""


class Summarizer(Protocol):
    def summarize(self, metadata: VideoMetadata, segments: list[Segment]) -> Any:
        """Return the parsed JSON object with the German "summary" and the
        "key_points" ({"start_seconds", "text"}). The structure is not
        guaranteed: the pipeline validates it. Raises SummarizerError."""
        ...


def build_prompt(metadata: VideoMetadata, segments: list[Segment]) -> str:
    transcript = "\n\n".join(
        f"[{int(start)}s] {text}" for start, text in group_into_paragraphs(segments)
    )
    return f"""Du fasst ein YouTube-Video anhand seines Transkripts zusammen.

Video-Metadaten:
- Titel: {metadata.title}
- Kanal: {metadata.channel}
- Dauer: {metadata.duration_seconds} Sekunden
- Originalsprache: {metadata.original_language}

Das Transkript enthält Zeitmarken in Sekunden, z. B. "[95s]" für Sekunde 95.

Aufgabe:
1. "summary": Eine Zusammenfassung in 2 bis 3 Sätzen: worum es im Video geht und
   was seine Kernaussage ist.
2. "key_points": Die 5 bis 10 wichtigsten Aussagen des Videos. Jeder Punkt hat
   "text" (eine Aussage in einem Satz) und "start_seconds" (ganze Zahl: die
   Sekunde im Video, an der die Aussage beginnt, aus den Zeitmarken des
   Transkripts, zwischen 0 und {metadata.duration_seconds}).

Schreibe Zusammenfassung und Kernpunkte IMMER auf Deutsch, auch wenn das Video
in einer anderen Sprache ist.

Antworte ausschließlich mit einem JSON-Objekt, ohne Erklärung und ohne
Code-Block, in genau dieser Form:
{{"summary": "...", "key_points": [{{"start_seconds": 0, "text": "..."}}]}}

Transkript:

{transcript}
"""


def extract_json(text: str) -> Any:
    """Parse JSON from model output, tolerating a surrounding code fence."""
    stripped = text.strip()
    fenced = _CODE_FENCE.match(stripped)
    if fenced:
        stripped = fenced.group(1).strip()
    try:
        return json.loads(stripped)
    except ValueError as error:
        raise SummarizerError(f"output is not valid JSON: {error}") from error


class ClaudeSummarizer:
    """Summarizer backed by `claude -p`. Not unit tested; verified manually."""

    def __init__(self, executable: str = "claude") -> None:
        self._executable = executable

    def summarize(self, metadata: VideoMetadata, segments: list[Segment]) -> Any:
        # The prompt goes via stdin: Transcripts exceed argv limits.
        command = [self._executable, "-p", "--output-format", "json"]
        try:
            completed = subprocess.run(
                command,
                input=build_prompt(metadata, segments),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=_TIMEOUT_SECONDS,
            )
        except FileNotFoundError as error:
            raise SummarizerError(
                f"`{self._executable}` not found; install Claude Code "
                "and log in with your Claude subscription"
            ) from error
        except subprocess.TimeoutExpired as error:
            raise SummarizerError(
                f"`claude -p` did not finish within {_TIMEOUT_SECONDS} seconds"
            ) from error
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise SummarizerError(
                f"`claude -p` exited with status {completed.returncode}: {detail}"
            )
        return extract_json(_result_text(completed.stdout))


def _result_text(stdout: str) -> str:
    """The model's answer from `claude -p --output-format json` output."""
    try:
        envelope = json.loads(stdout)
    except ValueError as error:
        raise SummarizerError(
            f"`claude -p` output is not valid JSON: {error}"
        ) from error
    if not isinstance(envelope, dict) or not isinstance(envelope.get("result"), str):
        raise SummarizerError("`claude -p` output has no result text")
    if envelope.get("is_error"):
        raise SummarizerError(f"`claude -p` reported an error: {envelope['result']}")
    return envelope["result"]
