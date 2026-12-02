"""The Distill pipeline: turns Video URLs into Transcript files via injected adapters."""

from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Protocol

from knowledge_distiller.transcript import (
    Segment,
    TranscriptHeader,
    TranscriptSource,
    render_transcript,
    transcript_file_name,
)
from knowledge_distiller.video_id import extract_video_id

__all__ = [
    "CaptionTrack",
    "Segment",
    "VideoMetadata",
    "VideoResult",
    "VideoSource",
    "VideoSourceError",
    "VideoStatus",
    "distill",
]


class VideoSourceError(Exception):
    """Raised by a VideoSource when a Video cannot be resolved or its captions not fetched."""


@dataclass(frozen=True)
class CaptionTrack:
    language: str
    automatic: bool


@dataclass(frozen=True)
class VideoMetadata:
    video_id: str
    title: str
    channel: str
    language: str | None
    caption_tracks: list[CaptionTrack]


class VideoSource(Protocol):
    def fetch_metadata(self, video_id: str) -> VideoMetadata: ...

    def fetch_captions(self, video_id: str, track: CaptionTrack) -> list[Segment]: ...


class VideoStatus(Enum):
    CREATED = "created"
    FAILED = "failed"


@dataclass(frozen=True)
class VideoResult:
    url: str
    status: VideoStatus
    video_id: str | None = None
    transcript_file: Path | None = None
    reason: str | None = None


def distill(
    urls: list[str],
    *,
    video_source: VideoSource,
    transcript_dir: Path,
    today: date,
) -> list[VideoResult]:
    return [_distill_one(url, video_source, transcript_dir, today) for url in urls]


def _distill_one(
    url: str, video_source: VideoSource, transcript_dir: Path, today: date
) -> VideoResult:
    video_id = extract_video_id(url)
    if video_id is None:
        return VideoResult(url, VideoStatus.FAILED, reason="Not a YouTube Video URL")
    try:
        metadata = video_source.fetch_metadata(video_id)
        if metadata.language is None:
            return _failed(url, video_id, "Original language of the Video is unknown")
        track = _original_language_captions(metadata.caption_tracks, metadata.language)
        if track is None:
            return _failed(url, video_id, "No manual captions in the Video's original language")
        segments = video_source.fetch_captions(video_id, track)
    except VideoSourceError as error:
        return _failed(url, video_id, str(error))

    content = render_transcript(
        TranscriptHeader(
            video_id=video_id,
            title=metadata.title,
            channel=metadata.channel,
            language=track.language,
            source=TranscriptSource.CAPTIONS,
        ),
        segments,
    )
    path = transcript_dir / transcript_file_name(today, metadata.title, video_id)
    try:
        _write_atomically(path, content)
    except OSError as error:
        return _failed(url, video_id, f"Could not write Transcript file: {error}")
    return VideoResult(url, VideoStatus.CREATED, video_id=video_id, transcript_file=path)


def _failed(url: str, video_id: str, reason: str) -> VideoResult:
    return VideoResult(url, VideoStatus.FAILED, video_id=video_id, reason=reason)


def _original_language_captions(
    tracks: list[CaptionTrack], original_language: str
) -> CaptionTrack | None:
    """Pick manual captions in the Video's original language; auto and translated ones never."""
    original = original_language.lower()
    manual = [track for track in tracks if not track.automatic]
    exact = [track for track in manual if track.language.lower() == original]
    same_language = [
        track for track in manual if _primary_subtag(track.language) == _primary_subtag(original)
    ]
    candidates = exact or same_language
    return candidates[0] if candidates else None


def _primary_subtag(language: str) -> str:
    return language.lower().split("-")[0]


def _write_atomically(path: Path, content: str) -> None:
    """Write via a hidden partial file so the Transcript folder never holds a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    try:
        partial.write_text(content, encoding="utf-8")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
