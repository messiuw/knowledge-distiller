"""Digest content: validation of Summarizer output and the HTML body."""

import html
from datetime import date
from typing import Any

from knowledge_distiller.models import KeyPoint, SummarizerOutput, VideoMetadata
from knowledge_distiller.transcript import format_timestamp

MIN_KEY_POINTS = 5
MAX_KEY_POINTS = 10


class InvalidSummarizerOutput(Exception):
    """The Summarizer's output does not have the required structure."""


def video_url(video_id: str, start_seconds: int | None = None) -> str:
    url = f"https://www.youtube.com/watch?v={video_id}"
    if start_seconds is not None:
        url += f"&t={start_seconds}s"
    return url


def video_marker(video_id: str) -> str:
    """Text that identifies the Video's Digest: the Video link in its body.

    The Digest store finds existing Digests by this marker, so it must be
    contained verbatim in every rendered Digest body.
    """
    return video_url(video_id)


def _non_empty_text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidSummarizerOutput(f"{what} is missing or empty")
    return value.strip()


def validate_summarizer_output(output: Any, duration_seconds: int) -> SummarizerOutput:
    """Check the Summarizer output (parsed JSON) and turn it into a SummarizerOutput.

    Expected shape: {"summary": str, "key_points": [{"start_seconds": int,
    "text": str}, ...]} with 5 to 10 Key Points. Start times must lie within
    the Video (0..duration; any non-negative time if the duration is unknown).
    Raises InvalidSummarizerOutput.
    """
    if not isinstance(output, dict):
        raise InvalidSummarizerOutput("output is not a JSON object")
    summary = _non_empty_text(output.get("summary"), "summary")
    raw_points = output.get("key_points")
    if not isinstance(raw_points, list):
        raise InvalidSummarizerOutput("key_points is not a list")
    if not MIN_KEY_POINTS <= len(raw_points) <= MAX_KEY_POINTS:
        raise InvalidSummarizerOutput(
            f"expected {MIN_KEY_POINTS} to {MAX_KEY_POINTS} Key Points, "
            f"got {len(raw_points)}"
        )
    points = []
    for number, raw in enumerate(raw_points, start=1):
        if not isinstance(raw, dict):
            raise InvalidSummarizerOutput(f"Key Point {number} is not an object")
        text = _non_empty_text(raw.get("text"), f"Key Point {number} text")
        start = raw.get("start_seconds")
        # bool is a subclass of int but never a valid time.
        if not isinstance(start, int) or isinstance(start, bool):
            raise InvalidSummarizerOutput(
                f"Key Point {number} start time is not an integer number of seconds"
            )
        if start < 0 or (duration_seconds > 0 and start > duration_seconds):
            raise InvalidSummarizerOutput(
                f"Key Point {number} start time {start}s is outside the Video "
                f"(0..{duration_seconds}s)"
            )
        points.append(KeyPoint(start, text))
    return SummarizerOutput(summary, points)


def _point_url(video_id: str, point: KeyPoint) -> str:
    return html.escape(video_url(video_id, point.start_seconds), quote=True)


def render_digest_html(
    metadata: VideoMetadata,
    output: SummarizerOutput,
    transcript_file_name: str,
    today: date,
) -> str:
    """The Digest body: metadata block, Summary, Key Points with time links.

    All text is HTML-escaped. The note title is stored separately. Key Points
    are listed by start time.
    """
    esc = html.escape
    url = esc(video_url(metadata.video_id), quote=True)
    items = "\n".join(
        f'<li><a href="{_point_url(metadata.video_id, point)}">'
        f"{format_timestamp(point.start_seconds)}</a> {esc(point.text)}</li>"
        for point in sorted(output.key_points, key=lambda p: p.start_seconds)
    )
    duration = (
        format_timestamp(metadata.duration_seconds)
        if metadata.duration_seconds > 0
        else "unbekannt"
    )
    return (
        f"<div><b>Kanal:</b> {esc(metadata.channel)}</div>\n"
        f'<div><b>Video:</b> <a href="{url}">{url}</a></div>\n'
        f"<div><b>Dauer:</b> {duration}</div>\n"
        f"<div><b>Verarbeitet am:</b> {today.isoformat()}</div>\n"
        f"<div><b>Transkript:</b> {esc(transcript_file_name)}</div>\n"
        "<h2>Zusammenfassung</h2>\n"
        f"<p>{esc(output.summary)}</p>\n"
        "<h2>Kernpunkte</h2>\n"
        f"<ul>\n{items}\n</ul>\n"
    )
