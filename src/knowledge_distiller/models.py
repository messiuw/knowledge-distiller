"""Plain data types shared by the pipeline and its adapters."""

from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class VideoMetadata:
    video_id: str
    title: str
    channel: str
    duration_seconds: int
    original_language: str | None


@dataclass(frozen=True)
class CaptionTrack:
    """One caption track a Video offers.

    `is_manual` is False for auto-generated and machine-translated tracks.
    """

    language: str
    is_manual: bool


@dataclass(frozen=True)
class Segment:
    """One timestamped piece of spoken text."""

    start_seconds: float
    text: str


class TranscriptSource(Enum):
    """Where a Transcript came from; `value` is shown in the Transcript header."""

    CAPTIONS = "captions"
    WHISPER = "Whisper"


@dataclass(frozen=True)
class WhisperResult:
    """The result of transcribing audio with Whisper: segments and the detected
    language. Not a Transcript in the glossary sense (which also carries a
    source and Video metadata)."""

    segments: list[Segment]
    language: str


class ResultStatus(Enum):
    CREATED = "created"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True)
class VideoResult:
    """Outcome of distilling one submitted URL."""

    url: str
    status: ResultStatus
    video_id: str | None = None
    message: str = ""


@dataclass(frozen=True)
class KeyPoint:
    """One of the Key Points of a Video, in German, with its start time."""

    start_seconds: int
    text: str


@dataclass(frozen=True)
class SummarizerOutput:
    """The validated result of summarizing a Video: the Summary (2-3 German
    sentences) and the Key Points."""

    summary: str
    key_points: list[KeyPoint]
