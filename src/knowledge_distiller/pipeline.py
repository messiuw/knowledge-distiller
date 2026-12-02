"""The Distill pipeline: the single seam between the CLI and the adapters."""

import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from knowledge_distiller.digest import (
    InvalidSummarizerOutput,
    render_digest_html,
    validate_summarizer_output,
)
from knowledge_distiller.digest_store import DigestStore, DigestStoreError
from knowledge_distiller.models import (
    CaptionTrack,
    ResultStatus,
    VideoMetadata,
    VideoResult,
)
from knowledge_distiller.summarizer import Summarizer, SummarizerError
from knowledge_distiller.transcript import render_transcript, transcript_file_name
from knowledge_distiller.urls import InvalidVideoUrl, extract_video_id
from knowledge_distiller.video_source import VideoSource, VideoSourceError


@dataclass(frozen=True)
class Options:
    """Behavior switches of a run. Later tickets add fields here."""


@dataclass(frozen=True)
class Adapters:
    """The injected adapters. Later tickets add fields here."""

    video_source: VideoSource
    summarizer: Summarizer
    digest_store: DigestStore


def distill(
    urls: Sequence[str],
    options: Options,
    adapters: Adapters,
    *,
    transcript_dir: Path,
    today: date | None = None,
    on_result: Callable[[VideoResult], None] | None = None,
    on_progress: Callable[[str, str], None] | None = None,
) -> list[VideoResult]:
    """Distill each URL and return one result per URL, in input order.

    A failure for one Video never aborts the others. `on_result` is called
    with each result as soon as it is known; `on_progress` with the URL and a
    short description of the step that is starting.
    """
    today = today or date.today()
    progress = on_progress or (lambda url, step: None)
    results = []
    for url in urls:
        result = _distill_one(url, adapters, transcript_dir, today, progress)
        results.append(result)
        if on_result:
            on_result(result)
    return results


def _failed(url: str, message: str, video_id: str | None = None) -> VideoResult:
    return VideoResult(url, ResultStatus.FAILED, video_id, message)


def _same_language(a: str, b: str) -> bool:
    return a.lower().split("-")[0] == b.lower().split("-")[0]


def _pick_manual_track(
    tracks: list[CaptionTrack], language: str
) -> CaptionTrack | None:
    """The manual track in the original language; auto-generated and
    translated tracks are never used."""
    manual = [t for t in tracks if t.is_manual and _same_language(t.language, language)]
    exact = [t for t in manual if t.language.lower() == language.lower()]
    return (exact or manual or [None])[0]


def _distill_one(
    url: str,
    adapters: Adapters,
    transcript_dir: Path,
    today: date,
    progress: Callable[[str, str], None],
) -> VideoResult:
    try:
        video_id = extract_video_id(url)
    except InvalidVideoUrl as error:
        return _failed(url, str(error))

    source = adapters.video_source
    try:
        progress(url, "reading Video information")
        metadata = source.get_metadata(video_id)
        language = metadata.original_language
        if not language:
            return _failed(
                url, "could not determine the original language of the Video", video_id
            )
        tracks = source.list_caption_tracks(video_id)
        track = _pick_manual_track(tracks, language)
        if track is None:
            return _failed(url, _no_track_message(tracks, language), video_id)
        progress(url, "downloading captions")
        segments = source.get_caption_segments(video_id, track)
        if not segments:
            return _failed(
                url,
                f"the manual captions in the original language ({language}) "
                "contain no text",
                video_id,
            )
        progress(url, "summarizing")
        raw_summary = adapters.summarizer.summarize(metadata, segments)
        output = validate_summarizer_output(raw_summary, metadata.duration_seconds)
        file_name = transcript_file_name(metadata, today)
        # Fail before the Notes write if the Transcript could not be written
        # anyway, so no Digest is left without its Transcript.
        _ensure_writable_dir(transcript_dir)
        progress(url, "writing Digest")
        # Digest first: if Notes fails, no Transcript file is written. A Digest
        # left behind by an earlier run whose Transcript write failed is
        # replaced, so a retry never creates a duplicate note.
        store = adapters.digest_store
        write_digest = store.replace if store.exists(video_id) else store.create
        write_digest(
            video_id,
            metadata.title.strip() or video_id,
            render_digest_html(metadata, output, file_name, today),
        )
    except VideoSourceError as error:
        return _failed(url, str(error), video_id)
    except SummarizerError as error:
        return _failed(url, f"summarizing failed: {error}", video_id)
    except InvalidSummarizerOutput as error:
        return _failed(url, f"invalid Summarizer output: {error}", video_id)
    except DigestStoreError as error:
        return _failed(url, f"could not write Digest: {error}", video_id)
    except TranscriptDirError as error:
        return _failed(url, f"could not write Transcript: {error}", video_id)
    progress(url, "writing Transcript")
    try:
        path = _write_transcript(
            transcript_dir / file_name, metadata, language, segments
        )
    except OSError as error:
        return _failed(
            url,
            f"could not write Transcript: {error}; the Digest was already "
            "written and is replaced when you run the Video again",
            video_id,
        )
    return VideoResult(url, ResultStatus.CREATED, video_id, str(path))


class TranscriptDirError(Exception):
    """The Transcript folder does not exist and cannot be created, or is not
    writable."""


def _ensure_writable_dir(directory: Path) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=directory):
            pass
    except OSError as error:
        raise TranscriptDirError(f"{directory}: {error}") from error


def _no_track_message(tracks: list[CaptionTrack], language: str) -> str:
    others = sorted({t.language for t in tracks if t.is_manual})
    message = f"no manual captions in the original language ({language})"
    if others:
        message += f"; manual captions exist only in: {', '.join(others)}"
    return message


def _write_transcript(
    path: Path, metadata: VideoMetadata, language: str, segments: list
) -> Path:
    text = render_transcript(metadata, language, segments)
    _write_atomically(path, text)
    return path


def _write_atomically(path: Path, text: str) -> None:
    """Write via a temporary file so no half-written Transcript is left."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
