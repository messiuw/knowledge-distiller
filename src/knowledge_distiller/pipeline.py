"""The Distill pipeline: the single seam between the CLI and the adapters."""

import os
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from knowledge_distiller.models import ResultStatus, VideoResult
from knowledge_distiller.transcript import render_transcript, transcript_file_name
from knowledge_distiller.urls import InvalidVideoUrl, extract_video_id
from knowledge_distiller.video_source import VideoSource, VideoSourceError


def distill(
    urls: Sequence[str],
    *,
    video_source: VideoSource,
    transcript_dir: Path,
    today: date | None = None,
) -> list[VideoResult]:
    """Distill each URL and return one result per URL, in input order.

    A failure for one Video never aborts the others.
    """
    today = today or date.today()
    return [_distill_one(url, video_source, transcript_dir, today) for url in urls]


def _failed(url: str, message: str, video_id: str | None = None) -> VideoResult:
    return VideoResult(url, ResultStatus.FAILED, video_id, message)


def _distill_one(
    url: str, video_source: VideoSource, transcript_dir: Path, today: date
) -> VideoResult:
    try:
        video_id = extract_video_id(url)
    except InvalidVideoUrl as error:
        return _failed(url, str(error))

    try:
        metadata = video_source.get_metadata(video_id)
        segments = video_source.get_manual_captions(video_id)
        if not segments:
            return _failed(
                url,
                "no manual captions in the original language "
                f"(language: {metadata.original_language or 'unknown'})",
                video_id,
            )
        text = render_transcript(
            metadata, metadata.original_language or "unknown", segments
        )
        path = transcript_dir / transcript_file_name(metadata, today)
        _write_atomically(path, text)
    except VideoSourceError as error:
        return _failed(url, str(error), video_id)
    except OSError as error:
        return _failed(url, f"could not write Transcript: {error}", video_id)
    return VideoResult(url, ResultStatus.CREATED, video_id, str(path))


def _write_atomically(path: Path, text: str) -> None:
    """Write via a temporary file so no half-written Transcript is left."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
