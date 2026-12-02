"""Summarizer adapter: narrow interface plus the `claude -p` implementation."""

import json
import re
import subprocess
import tempfile
from typing import Any, Protocol

from knowledge_distiller.digest import InvalidSummarizerOutput
from knowledge_distiller.models import Segment, VideoMetadata

_TIMEOUT_SECONDS = 900
_PROMPT_GROUP_SECONDS = 10
_CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n(.*?)\n?```\s*$", re.DOTALL)


class SummarizerError(Exception):
    """The Summarizer could not produce any output."""


class Summarizer(Protocol):
    def summarize(self, metadata: VideoMetadata, segments: list[Segment]) -> Any:
        """Return the parsed JSON object with the German "summary" and the
        "key_points" ({"start_seconds", "text"}). The structure is not
        guaranteed: the pipeline validates it. Raises SummarizerError."""
        ...


def _prompt_lines(segments: list[Segment]) -> list[str]:
    """Transcript lines "[<seconds>s] text", one per ~10 seconds of speech, so
    Key Points can point at the moment a statement is made."""
    lines: list[str] = []
    group_start = 0.0
    parts: list[str] = []
    for segment in segments:
        if parts and segment.start_seconds - group_start >= _PROMPT_GROUP_SECONDS:
            lines.append(f"[{int(group_start)}s] {' '.join(parts)}")
            parts = []
        if not parts:
            group_start = segment.start_seconds
        parts.append(segment.text)
    if parts:
        lines.append(f"[{int(group_start)}s] {' '.join(parts)}")
    return lines


def build_prompt(metadata: VideoMetadata, segments: list[Segment]) -> str:
    transcript = "\n".join(_prompt_lines(segments))
    if metadata.duration_seconds > 0:
        duration_line = f"- Dauer: {metadata.duration_seconds} Sekunden\n"
        range_hint = f", zwischen 0 und {metadata.duration_seconds}"
    else:
        duration_line = ""
        range_hint = ""
    return f"""Du fasst ein YouTube-Video anhand seines Transkripts zusammen.

Video-Metadaten:
- Titel: {metadata.title}
- Kanal: {metadata.channel}
{duration_line}- Originalsprache: {metadata.original_language}

Das Transkript enthält Zeitmarken in Sekunden, z. B. "[95s]" für Sekunde 95.
Jede Zeile beginnt mit der Zeitmarke ihres ersten Satzteils.

Aufgabe:
1. "summary": Eine Zusammenfassung in 2 bis 3 Sätzen: worum es im Video geht und
   was seine Kernaussage ist.
2. "key_points": Die 5 bis 10 wichtigsten Aussagen des Videos. Jeder Punkt hat
   "text" (eine Aussage in einem Satz) und "start_seconds" (ganze Zahl: die
   Sekunde im Video, an der die Aussage gemacht wird, aus den Zeitmarken des
   Transkripts{range_hint}).

Schreibe Zusammenfassung und Kernpunkte IMMER auf Deutsch, auch wenn das Video
in einer anderen Sprache ist.

Antworte ausschließlich mit einem JSON-Objekt, ohne Erklärung und ohne
Code-Block, in genau dieser Form:
{{"summary": "...", "key_points": [{{"start_seconds": 0, "text": "..."}}]}}

Transkript:

{transcript}
"""


def extract_json(text: str) -> Any:
    """Parse JSON from model output, tolerating a surrounding code fence or
    text around the object (first `{` to last `}`).

    Raises InvalidSummarizerOutput if no JSON can be parsed.
    """
    stripped = text.strip()
    fenced = _CODE_FENCE.match(stripped)
    if fenced:
        stripped = fenced.group(1).strip()
    try:
        return json.loads(stripped)
    except ValueError as error:
        first, last = stripped.find("{"), stripped.rfind("}")
        if first != -1 and last > first:
            try:
                return json.loads(stripped[first : last + 1])
            except ValueError:
                pass
        raise InvalidSummarizerOutput(f"output is not valid JSON: {error}") from error


class ClaudeSummarizer:
    """Summarizer backed by `claude -p`. Not unit tested; verified manually."""

    def __init__(self, executable: str = "claude") -> None:
        self._executable = executable

    def summarize(self, metadata: VideoMetadata, segments: list[Segment]) -> Any:
        # The prompt goes via stdin: Transcripts exceed argv limits. The
        # model only has to answer, so it runs without tools, slash commands
        # or saved sessions, in an empty temporary directory (no project
        # files or CLAUDE.md to pick up).
        command = [
            self._executable,
            "-p",
            "--output-format",
            "json",
            "--tools",
            "",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]
        try:
            with tempfile.TemporaryDirectory(prefix="distill-claude-") as work_dir:
                completed = subprocess.run(
                    command,
                    input=build_prompt(metadata, segments),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=_TIMEOUT_SECONDS,
                    cwd=work_dir,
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
        except OSError as error:
            raise SummarizerError(f"could not run `claude -p`: {error}") from error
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
    if not isinstance(envelope, dict):
        raise SummarizerError("`claude -p` output is not a JSON object")
    result = envelope.get("result")
    subtype = envelope.get("subtype")
    if envelope.get("is_error") or (subtype is not None and subtype != "success"):
        cause = result if isinstance(result, str) and result else "no details"
        raise SummarizerError(
            f"`claude -p` reported an error ({subtype or 'unknown'}): {cause}"
        )
    if not isinstance(result, str):
        raise SummarizerError("`claude -p` output has no result text")
    return result
