"""Rendering of a Transcript file: paragraphs, timestamps, name and header."""

import re
from datetime import date

from knowledge_distiller.models import Segment, TranscriptSource, VideoMetadata

_PARAGRAPH_TARGET_SECONDS = 30
_PARAGRAPH_MAX_SECONDS = 60
# Sentence-ending punctuation, optionally followed by closing quotes/brackets.
_SENTENCE_END = re.compile(r"[.!?…][\"'”’»)\]]*$")
_FORBIDDEN_IN_FILE_NAMES = re.compile(r'[\x00-\x1f/\\:*?"<>|]')
# APFS allows 255 UTF-8 bytes per file name; leave room for the date, the
# Video ID, ".md" and the ".tmp" suffix of the atomic write.
_MAX_TITLE_BYTES = 200


def format_timestamp(seconds: float) -> str:
    """`mm:ss`, or `h:mm:ss` from one hour on."""
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def group_into_paragraphs(segments: list[Segment]) -> list[tuple[float, str]]:
    """Group segments into (start_seconds, text) paragraphs.

    A paragraph ends at a sentence end once it spans about 30 seconds, or
    unconditionally after 60 seconds.
    """
    paragraphs: list[tuple[float, str]] = []
    start = 0.0
    parts: list[str] = []
    for segment in segments:
        if not parts:
            start = segment.start_seconds
        parts.append(segment.text)
        span = segment.start_seconds - start
        at_sentence_end = _SENTENCE_END.search(segment.text) is not None
        if span >= _PARAGRAPH_MAX_SECONDS or (
            span >= _PARAGRAPH_TARGET_SECONDS and at_sentence_end
        ):
            paragraphs.append((start, " ".join(parts)))
            parts = []
    if parts:
        paragraphs.append((start, " ".join(parts)))
    return paragraphs


def sanitize_title(title: str) -> str:
    cleaned = _FORBIDDEN_IN_FILE_NAMES.sub(" ", title)
    cleaned = " ".join(cleaned.split()).strip(". ")
    truncated = cleaned.encode("utf-8")[:_MAX_TITLE_BYTES]
    # Dropping an incomplete trailing character keeps the cut on a boundary.
    cleaned = truncated.decode("utf-8", errors="ignore")
    return cleaned.strip(". ") or "untitled"


def transcript_file_name(metadata: VideoMetadata, today: date) -> str:
    title = sanitize_title(metadata.title)
    return f"{today.isoformat()} {title} [{metadata.video_id}].md"


def render_transcript(
    metadata: VideoMetadata,
    language: str,
    source: TranscriptSource,
    segments: list[Segment],
) -> str:
    url = f"https://www.youtube.com/watch?v={metadata.video_id}"
    header = [
        f"# {metadata.title}",
        "",
        f"- Channel: {metadata.channel}",
        f"- URL: {url}",
        f"- Language: {language}",
        f"- Source: {source.value}",
        "",
    ]
    body = [
        f"[{format_timestamp(start)}] {text}"
        for start, text in group_into_paragraphs(segments)
    ]
    return "\n".join(header) + "\n" + "\n\n".join(body) + "\n"
