"""The Digest: Summary and Key Points parsed from Summarizer output and rendered as HTML."""

import json
import re
from dataclasses import dataclass
from datetime import date
from html import escape

from knowledge_distiller.transcript import format_timestamp

_TIMESTAMP = re.compile(r"\[?(?:(\d+):)?(\d{1,2}):(\d{2})\]?")


@dataclass(frozen=True)
class KeyPoint:
    start_seconds: int
    text: str


@dataclass(frozen=True)
class SummarizerResult:
    """The Summary and Key Points a Summarizer produced for one Video."""

    summary: str
    key_points: list[KeyPoint]


@dataclass(frozen=True)
class DigestHeader:
    video_id: str
    title: str
    channel: str
    duration_seconds: int
    processed_on: date
    transcript_file_name: str


class InvalidSummaryError(ValueError):
    """Raised when Summarizer output does not hold a usable SummarizerResult and Key Points."""


def parse_summarizer_output(
    output: str, duration_seconds: int, min_key_points: int, max_key_points: int
) -> SummarizerResult:
    """Parse the JSON object in Summarizer output, tolerating surrounding prose or code fences.
    The number of Key Points must be within the given bounds."""
    start, end = output.find("{"), output.rfind("}")
    if start == -1 or end < start:
        raise InvalidSummaryError("no JSON object found")
    try:
        data = json.loads(output[start : end + 1])
    except json.JSONDecodeError as error:
        raise InvalidSummaryError(f"not valid JSON ({error})") from error
    if not isinstance(data, dict):
        raise InvalidSummaryError("not a JSON object")

    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise InvalidSummaryError("summary is missing or empty")
    points = data.get("key_points")
    if not isinstance(points, list):
        raise InvalidSummaryError("key_points is not a list")
    if not min_key_points <= len(points) <= max_key_points:
        raise InvalidSummaryError(
            f"expected {min_key_points} to {max_key_points} key points, got {len(points)}"
        )
    return SummarizerResult(
        summary=summary.strip(),
        key_points=[_parse_key_point(point, duration_seconds) for point in points],
    )


def _parse_key_point(point: object, duration_seconds: int) -> KeyPoint:
    if not isinstance(point, dict):
        raise InvalidSummaryError("key point is not an object")
    text, start = point.get("text"), point.get("start")
    if not isinstance(text, str) or not text.strip():
        raise InvalidSummaryError("key point text is missing or empty")
    if not isinstance(start, str):
        raise InvalidSummaryError("key point start is missing")
    start_seconds = _parse_timestamp(start)
    if start_seconds > duration_seconds:
        raise InvalidSummaryError(f"key point start {start} is after the end of the Video")
    return KeyPoint(start_seconds, text.strip())


def render_digest_html(header: DigestHeader, result: SummarizerResult) -> str:
    """Render the Digest as the body of an Apple Notes note: Notes' AppleScript `body` property
    takes HTML, and Notes uses the first line (the <h1>) as the note's title."""
    url = f"https://www.youtube.com/watch?v={header.video_id}"
    key_points = "".join(
        f'<li><a href="{escape(url)}&amp;t={point.start_seconds}s">'
        f"[{format_timestamp(point.start_seconds)}]</a> {escape(point.text)}</li>"
        for point in result.key_points
    )
    return (
        f"<h1>{escape(header.title)}</h1>"
        f"<div>Kanal: {escape(header.channel)}</div>"
        f'<div>Video: <a href="{escape(url)}">{escape(url)}</a></div>'
        f"<div>Dauer: {format_timestamp(header.duration_seconds)}</div>"
        f"<div>Verarbeitet: {header.processed_on.isoformat()}</div>"
        f"<div>Transcript: {escape(header.transcript_file_name)}</div>"
        "<h2>Zusammenfassung</h2>"
        f"<div>{escape(result.summary)}</div>"
        "<h2>Kernaussagen</h2>"
        f"<ul>{key_points}</ul>"
    )


def _parse_timestamp(value: str) -> int:
    match = _TIMESTAMP.fullmatch(value.strip())
    if match is None:
        raise InvalidSummaryError(f"key point start {value!r} is not a timestamp")
    hours, minutes, seconds = (int(part) if part else 0 for part in match.groups())
    if seconds > 59 or (hours and minutes > 59):
        raise InvalidSummaryError(f"key point start {value!r} is not a timestamp")
    return hours * 3600 + minutes * 60 + seconds
