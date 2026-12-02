"""The Distill pipeline: turns Video URLs into Digests and Transcript files."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Protocol

from knowledge_distiller.digest import (
    DigestHeader,
    InvalidSummaryError,
    parse_summarizer_output,
    render_digest_html,
)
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
    "Digest",
    "DigestStore",
    "DigestStoreError",
    "Segment",
    "Summarizer",
    "SummarizerError",
    "VideoMetadata",
    "VideoResult",
    "VideoSource",
    "VideoSourceError",
    "VideoStatus",
    "distill",
]


class VideoSourceError(Exception):
    """Raised by a VideoSource when a Video cannot be resolved or its captions not fetched."""


class SummarizerError(Exception):
    """Raised by a Summarizer when it cannot produce output for a Transcript."""


class DigestStoreError(Exception):
    """Raised by a DigestStore when a Digest cannot be written."""


@dataclass(frozen=True)
class CaptionTrack:
    language: str
    automatic: bool


@dataclass(frozen=True)
class VideoMetadata:
    video_id: str
    title: str
    channel: str
    duration_seconds: int
    language: str | None
    caption_tracks: list[CaptionTrack]


class VideoSource(Protocol):
    def fetch_metadata(self, video_id: str) -> VideoMetadata: ...

    def fetch_captions(self, video_id: str, track: CaptionTrack) -> list[Segment]: ...


class Summarizer(Protocol):
    def summarize(self, metadata: VideoMetadata, transcript: str) -> str:
        """Return raw output holding a German Summary and Key Points for the Transcript."""
        ...


@dataclass(frozen=True)
class Digest:
    video_id: str
    title: str
    html: str


class DigestStore(Protocol):
    def create(self, digest: Digest) -> None: ...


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
    summarizer: Summarizer,
    digest_store: DigestStore,
    transcript_dir: Path,
    today: date,
) -> list[VideoResult]:
    run = _Run(video_source, summarizer, digest_store, transcript_dir, today)
    return [run.distill_one(url) for url in urls]


@dataclass(frozen=True)
class _Run:
    video_source: VideoSource
    summarizer: Summarizer
    digest_store: DigestStore
    transcript_dir: Path
    today: date

    def distill_one(self, url: str) -> VideoResult:
        video_id = extract_video_id(url)
        if video_id is None:
            return VideoResult(url, VideoStatus.FAILED, reason="Not a YouTube Video URL")
        try:
            metadata = self.video_source.fetch_metadata(video_id)
            if metadata.language is None:
                return _failed(url, video_id, "Original language of the Video is unknown")
            track = _original_language_captions(metadata.caption_tracks, metadata.language)
            if track is None:
                return _failed(url, video_id, "No manual captions in the Video's original language")
            segments = self.video_source.fetch_captions(video_id, track)
        except VideoSourceError as error:
            return _failed(url, video_id, str(error))

        transcript = render_transcript(
            TranscriptHeader(
                video_id=video_id,
                title=metadata.title,
                channel=metadata.channel,
                language=track.language,
                source=TranscriptSource.CAPTIONS,
            ),
            segments,
        )
        file_name = transcript_file_name(self.today, metadata.title, video_id)

        try:
            output = self.summarizer.summarize(metadata, transcript)
        except SummarizerError as error:
            return _failed(url, video_id, f"Summarization failed: {error}")
        try:
            result = parse_summarizer_output(output, metadata.duration_seconds)
        except InvalidSummaryError as error:
            return _failed(url, video_id, f"Invalid Summarizer output: {error}")
        html = render_digest_html(
            DigestHeader(
                video_id=video_id,
                title=metadata.title,
                channel=metadata.channel,
                duration_seconds=metadata.duration_seconds,
                processed_on=self.today,
                transcript_file_name=file_name,
            ),
            result,
        )
        digest = Digest(video_id=video_id, title=metadata.title, html=html)
        path = self.transcript_dir / file_name
        try:
            with _staged_file(path, transcript) as commit_transcript_file:
                try:
                    self.digest_store.create(digest)
                except DigestStoreError as error:
                    return _failed(url, video_id, f"Could not write Digest: {error}")
                commit_transcript_file()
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


@contextmanager
def _staged_file(path: Path, content: str) -> Iterator[Callable[[], Path]]:
    """Write content under a hidden name next to path. It only becomes path when the yielded
    commit is called, so the Transcript file appears after the Digest and never half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    try:
        partial.write_text(content, encoding="utf-8")
        yield lambda: partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
