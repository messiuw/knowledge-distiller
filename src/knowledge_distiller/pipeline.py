"""The Distill pipeline: turns Video URLs into Digests and Transcript files."""

import tempfile
import time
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
    format_timestamp,
    render_transcript,
    transcript_file_name,
)
from knowledge_distiller.video_id import extract_video_id

__all__ = [
    "CaptionTrack",
    "Digest",
    "DigestStore",
    "DigestStoreError",
    "Options",
    "Segment",
    "Summarizer",
    "SummarizerError",
    "Transcriber",
    "TranscriberError",
    "TranscriberResult",
    "VideoMetadata",
    "VideoResult",
    "VideoSource",
    "VideoSourceError",
    "VideoStatus",
    "distill",
]


class VideoSourceError(Exception):
    """Raised by a VideoSource when a Video cannot be resolved or its captions or audio not
    fetched."""


class TranscriberError(Exception):
    """Raised by a Transcriber when it cannot transcribe an audio file."""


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

    def download_audio(self, video_id: str, directory: Path) -> Path:
        """Download the Video's audio into directory and return the file's path."""
        ...


@dataclass(frozen=True)
class TranscriberResult:
    language: str
    segments: list[Segment]


class Transcriber(Protocol):
    def transcribe(self, audio: Path) -> TranscriberResult:
        """Transcribe the audio file, detecting the spoken language."""
        ...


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

    def replace(self, digest: Digest) -> None:
        """Create the Digest and remove any existing Digest of the same Video. The new Digest is
        stored first, so a failure never leaves the Video without one."""
        ...


DEFAULT_MIN_KEY_POINTS = 5
DEFAULT_MAX_KEY_POINTS = 10


@dataclass(frozen=True)
class Options:
    transcribe: bool = False
    """Always transcribe the audio, even when suitable captions exist."""
    force: bool = False
    """Distill Videos that were already distilled again, replacing their Digest and Transcript
    file."""
    min_key_points: int = DEFAULT_MIN_KEY_POINTS
    """Lower bound for the number of Key Points in a Digest."""
    max_key_points: int = DEFAULT_MAX_KEY_POINTS
    """Upper bound for the number of Key Points in a Digest."""


LONG_VIDEO_SECONDS = 3 * 3600


class VideoStatus(Enum):
    CREATED = "created"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True)
class VideoResult:
    url: str
    status: VideoStatus
    video_id: str | None = None
    transcript_file: Path | None = None
    reason: str | None = None
    warning: str | None = None
    """Set on a created Video when the Digest and Transcript file are written but a cleanup step
    failed."""


def distill(
    urls: list[str],
    options: Options,
    *,
    video_source: VideoSource,
    transcriber: Transcriber,
    summarizer: Summarizer,
    digest_store: DigestStore,
    transcript_dir: Path,
    cache_dir: Path,
    today: date,
    progress: Callable[[str], None],
) -> list[VideoResult]:
    """Distill every URL and return one result per URL, in input order. A failing Video never
    stops the others. cache_dir holds finished Transcripts until their Video is fully distilled,
    so a retry does not fetch or transcribe them again."""
    run = _Run(
        options,
        video_source,
        transcriber,
        summarizer,
        digest_store,
        transcript_dir,
        cache_dir,
        today,
        progress,
    )
    return [run.distill_one(url) for url in urls]


class _VideoFailed(Exception):
    """Ends processing of one Video; its message is the reason reported for that Video."""


@dataclass(frozen=True)
class _Transcript:
    language: str
    source: TranscriptSource
    segments: list[Segment]


@dataclass(frozen=True)
class _Run:
    options: Options
    video_source: VideoSource
    transcriber: Transcriber
    summarizer: Summarizer
    digest_store: DigestStore
    transcript_dir: Path
    cache_dir: Path
    today: date
    progress: Callable[[str], None]

    def distill_one(self, url: str) -> VideoResult:
        video_id = extract_video_id(url)
        if video_id is None:
            return VideoResult(url, VideoStatus.FAILED, reason="Not a YouTube Video URL")
        existing = _existing_transcript_files(self.transcript_dir, video_id)
        if existing and not self.options.force:
            return VideoResult(
                url,
                VideoStatus.SKIPPED,
                video_id=video_id,
                reason=f"Already distilled: {existing[0].name}",
            )
        self._report(video_id, "Starting")
        try:
            path, warning = self._distill_video(video_id, existing)
        except _VideoFailed as failure:
            return _failed(url, video_id, str(failure))
        except Exception as error:
            # A bug or unexpected adapter error must not stop the batch; it is reported as this
            # Video's failure.
            return _failed(url, video_id, f"Unexpected error: {type(error).__name__}: {error}")
        return VideoResult(
            url, VideoStatus.CREATED, video_id=video_id, transcript_file=path, warning=warning
        )

    def _distill_video(self, video_id: str, existing_files: list[Path]) -> tuple[Path, str | None]:
        try:
            metadata = self.video_source.fetch_metadata(video_id)
        except VideoSourceError as error:
            raise _VideoFailed(str(error)) from error
        if metadata.duration_seconds > LONG_VIDEO_SECONDS:
            self._report(
                video_id,
                f"Warning: Video is {format_timestamp(metadata.duration_seconds)} long; "
                "transcription and summarization may take a long time.",
            )
        transcript = self._cached_transcript(video_id)
        if transcript is None:
            transcript = self._obtain_and_cache_transcript(metadata)
        file_name = transcript_file_name(self.today, metadata.title, video_id)

        self._report(video_id, "Summarizing")
        started = time.monotonic()
        try:
            output = self.summarizer.summarize(metadata, transcript)
        except SummarizerError as error:
            raise _VideoFailed(f"Summarization failed: {error}") from error
        self._report(video_id, f"Summarized in {_elapsed(started)}")
        try:
            result = parse_summarizer_output(
                output,
                metadata.duration_seconds,
                self.options.min_key_points,
                self.options.max_key_points,
            )
        except InvalidSummaryError as error:
            raise _VideoFailed(f"Invalid Summarizer output: {error}") from error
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
        self._report(video_id, "Writing Digest")
        path = self.transcript_dir / file_name
        try:
            with _staged_file(path, transcript) as commit_transcript_file:
                try:
                    if existing_files:
                        self.digest_store.replace(digest)
                    else:
                        self.digest_store.create(digest)
                except DigestStoreError as error:
                    raise _VideoFailed(f"Could not write Digest: {error}") from error
                commit_transcript_file()
        except OSError as error:
            raise _VideoFailed(f"Could not write Transcript file: {error}") from error
        failures = self._remove_cache_entries(video_id)
        failures += self._remove_old_files([old for old in existing_files if old != path])
        warning = None
        if failures:
            warning = "Digest and Transcript file written, but cleanup failed: " + "; ".join(
                failures
            )
        return path, warning

    def _cached_transcript(self, video_id: str) -> str | None:
        """The rendered Transcript cached by an earlier, unfinished run. A cached captions
        Transcript does not satisfy the transcribe option."""
        sources = [TranscriptSource.WHISPER]
        if not self.options.transcribe:
            sources.insert(0, TranscriptSource.CAPTIONS)
        for source in sources:
            path = _cache_path(self.cache_dir, video_id, source)
            try:
                transcript = path.read_text(encoding="utf-8")
                self._report(video_id, "Using cached Transcript")
                return transcript
            except FileNotFoundError:
                continue
            except OSError as error:
                raise _VideoFailed(
                    f"Could not read cached Transcript {path.name}: {error}"
                ) from error
        return None

    def _obtain_and_cache_transcript(self, metadata: VideoMetadata) -> str:
        obtained = self._obtain_transcript(metadata)
        if not any(segment.text.strip() for segment in obtained.segments):
            raise _VideoFailed("Transcript has no text")
        transcript = render_transcript(
            TranscriptHeader(
                video_id=metadata.video_id,
                title=metadata.title,
                channel=metadata.channel,
                language=obtained.language,
                source=obtained.source,
            ),
            obtained.segments,
        )
        path = _cache_path(self.cache_dir, metadata.video_id, obtained.source)
        try:
            _write_atomically(path, transcript)
        except OSError as error:
            raise _VideoFailed(f"Could not write Transcript cache: {error}") from error
        return transcript

    def _remove_cache_entries(self, video_id: str) -> list[str]:
        failures: list[str] = []
        for source in TranscriptSource:
            path = _cache_path(self.cache_dir, video_id, source)
            try:
                path.unlink(missing_ok=True)
            except OSError as error:
                failures.append(f"Could not remove cached Transcript {path.name}: {error}")
        return failures

    def _remove_old_files(self, old_files: list[Path]) -> list[str]:
        """Remove every old Transcript file and return the failures; the new Digest and Transcript
        file are already written by then."""
        failures: list[str] = []
        for old_file in old_files:
            try:
                old_file.unlink()
            except OSError as error:
                failures.append(f"Could not remove old Transcript file {old_file.name}: {error}")
        return failures

    def _obtain_transcript(self, metadata: VideoMetadata) -> _Transcript:
        """Manual captions in the original language take precedence; otherwise, or when the
        transcribe option is set, the audio is transcribed."""
        track = None
        if not self.options.transcribe and metadata.language is not None:
            track = _original_language_captions(metadata.caption_tracks, metadata.language)
        if track is not None:
            self._report(metadata.video_id, "Fetching captions")
            try:
                segments = self.video_source.fetch_captions(metadata.video_id, track)
            except VideoSourceError as error:
                raise _VideoFailed(str(error)) from error
            return _Transcript(track.language, TranscriptSource.CAPTIONS, segments)

        transcribed = self._transcribe_audio(metadata.video_id)
        return _Transcript(transcribed.language, TranscriptSource.WHISPER, transcribed.segments)

    def _transcribe_audio(self, video_id: str) -> TranscriberResult:
        with tempfile.TemporaryDirectory(prefix="knowledge-distiller-") as directory:
            self._report(video_id, "Downloading audio")
            try:
                audio = self.video_source.download_audio(video_id, Path(directory))
            except VideoSourceError as error:
                raise _VideoFailed(str(error)) from error
            self._report(video_id, "Transcribing audio")
            started = time.monotonic()
            try:
                transcribed = self.transcriber.transcribe(audio)
            except TranscriberError as error:
                raise _VideoFailed(f"Transcription failed: {error}") from error
            self._report(video_id, f"Transcribed in {_elapsed(started)}")
            return transcribed

    def _report(self, video_id: str, message: str) -> None:
        self.progress(f"[{video_id}] {message}")


def _elapsed(started: float) -> str:
    minutes, seconds = divmod(int(time.monotonic() - started), 60)
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def _existing_transcript_files(transcript_dir: Path, video_id: str) -> list[Path]:
    """Transcript files of the Video, whatever their date or title."""
    if not transcript_dir.is_dir():
        return []
    suffix = f"[{video_id}].md"
    return sorted(path for path in transcript_dir.iterdir() if path.name.endswith(suffix))


def _cache_path(cache_dir: Path, video_id: str, source: TranscriptSource) -> Path:
    return cache_dir / f"{video_id}.{source.name.lower()}.md"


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
    commit is called, so the file never appears half-written and only once the caller decides."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    try:
        partial.write_text(content, encoding="utf-8")
        yield lambda: partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def _write_atomically(path: Path, content: str) -> None:
    with _staged_file(path, content) as commit:
        commit()
