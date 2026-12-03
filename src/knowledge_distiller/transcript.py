"""Renders a Transcript as a Markdown file: header plus timestamped paragraphs."""

import re
from dataclasses import dataclass
from datetime import date
from enum import Enum

PARAGRAPH_SOFT_LIMIT_SECONDS = 30
PARAGRAPH_HARD_LIMIT_SECONDS = 60
MAX_FILE_TITLE_LENGTH = 120

_FORBIDDEN_IN_FILE_NAME = re.compile(r'[/\\:*?"<>|\x00-\x1f\x7f]')
_SENTENCE_END = (".", "!", "?", "…")


@dataclass(frozen=True)
class Segment:
    start: float
    text: str


class TranscriptSource(Enum):
    CAPTIONS = "captions"
    WHISPER = "Whisper"


@dataclass(frozen=True)
class TranscriptHeader:
    video_id: str
    title: str
    channel: str
    language: str
    source: TranscriptSource


def transcript_file_name(processed_on: date, title: str, video_id: str) -> str:
    return f"{processed_on.isoformat()} {_file_title(title)} [{video_id}].md"


def render_transcript(header: TranscriptHeader, segments: list[Segment]) -> str:
    paragraphs = "\n\n".join(
        f"[{format_timestamp(start)}] {text}" for start, text in _paragraphs(segments)
    )
    return (
        f"# {_single_line(header.title)}\n"
        "\n"
        f"- Channel: {_single_line(header.channel)}\n"
        f"- URL: https://www.youtube.com/watch?v={header.video_id}\n"
        f"- Language: {header.language}\n"
        f"- Source: {header.source.value}\n"
        "\n"
        "## Transcript\n"
        "\n"
        f"{paragraphs}\n"
    )


def _paragraphs(segments: list[Segment]) -> list[tuple[float, str]]:
    """Group segments into paragraphs: break after a sentence once a paragraph spans the soft
    limit, and unconditionally once it spans the hard limit."""
    paragraphs: list[tuple[float, list[str]]] = []
    for segment in segments:
        text = _single_line(segment.text)
        if not text:
            continue
        if paragraphs:
            start, texts = paragraphs[-1]
            span = segment.start - start
            ends_sentence = texts[-1].endswith(_SENTENCE_END)
            if span < PARAGRAPH_HARD_LIMIT_SECONDS and not (
                span >= PARAGRAPH_SOFT_LIMIT_SECONDS and ends_sentence
            ):
                texts.append(text)
                continue
        paragraphs.append((segment.start, [text]))
    return [(start, " ".join(texts)) for start, texts in paragraphs]


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _single_line(text: str) -> str:
    return " ".join(text.split())


def _file_title(title: str) -> str:
    cleaned = _single_line(_FORBIDDEN_IN_FILE_NAME.sub(" ", title))
    cleaned = cleaned[:MAX_FILE_TITLE_LENGTH].strip().rstrip(".").strip()
    return cleaned or "Untitled"
