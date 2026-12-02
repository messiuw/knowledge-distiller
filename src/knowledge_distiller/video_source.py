"""VideoSource adapter: narrow interface plus the yt-dlp implementation."""

import copy
import functools
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import yt_dlp

from knowledge_distiller.models import CaptionTrack, Segment, VideoMetadata
from knowledge_distiller.progress import CoarsePercent


class VideoSourceError(Exception):
    """The Video could not be read from its source."""


class VideoSource(Protocol):
    """Reports what a Video offers; the pipeline decides what to use."""

    def get_metadata(self, video_id: str) -> VideoMetadata:
        """Resolve the metadata of a Video, including its original language
        (None if it cannot be determined). Raises VideoSourceError."""
        ...

    def list_caption_tracks(self, video_id: str) -> list[CaptionTrack]:
        """All caption tracks of the Video: manual, auto-generated, translated.

        Raises VideoSourceError.
        """
        ...

    def get_caption_segments(self, video_id: str, track: CaptionTrack) -> list[Segment]:
        """Download one track. Raises VideoSourceError if it cannot be read."""
        ...

    def download_audio(self, video_id: str, directory: Path) -> Path:
        """Download the audio of the Video into `directory` (any audio format)
        and return the file. Raises VideoSourceError."""
        ...


class _QuietLogger:
    """Keeps yt-dlp from printing; errors reach the user via VideoSourceError."""

    def debug(self, message: str) -> None:
        pass

    def warning(self, message: str) -> None:
        pass

    def error(self, message: str) -> None:
        pass


_YDL_OPTIONS: dict[str, Any] = {
    "logger": _QuietLogger(),
    "skip_download": True,
    # Metadata must not depend on a downloadable format being available.
    "ignore_no_formats_error": True,
}


def _original_language(info: dict[str, Any]) -> str | None:
    """Determine the spoken language of the Video.

    yt-dlp's YouTube extractor marks the original auto-caption track as
    `<lang>-orig`; failing that, the audio format with the highest
    `language_preference` is the original; last resort is `info["language"]`.
    """
    for key in info.get("automatic_captions") or {}:
        if key.endswith("-orig"):
            return key.removesuffix("-orig")

    candidates = [f for f in info.get("formats") or [] if f.get("language")]
    if candidates:
        best = max(f.get("language_preference") or 0 for f in candidates)
        languages = {
            f["language"]
            for f in candidates
            if (f.get("language_preference") or 0) == best
        }
        # Equal preference for several languages tells us nothing.
        if len(languages) == 1:
            return languages.pop()

    return info.get("language") or None


def _parse_json3(raw: bytes) -> list[Segment]:
    """Parse a YouTube json3 caption document into timestamped segments."""
    try:
        document = json.loads(raw.decode("utf-8"))
    except ValueError as error:  # includes UnicodeDecodeError
        raise VideoSourceError(
            f"caption download is not valid JSON: {error}"
        ) from error
    if not isinstance(document, dict):
        raise VideoSourceError("caption download has an unexpected structure")
    segments = []
    for event in document.get("events") or []:
        text = "".join(seg.get("utf8", "") for seg in event.get("segs") or [])
        text = " ".join(text.split())
        if text:
            segments.append(Segment(event.get("tStartMs", 0) / 1000, text))
    return segments


def _adapter_contract[**P, R](
    action: str,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Callers only ever see VideoSourceError: anything unexpected that a
    method raises (e.g. an odd value in yt-dlp's information) is converted."""

    def decorate(method: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(method)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return method(*args, **kwargs)
            except VideoSourceError:
                raise
            except Exception as error:
                raise VideoSourceError(f"could not {action}: {error!r}") from error

        return wrapper

    return decorate


class YtDlpVideoSource:
    """VideoSource backed by yt-dlp. Not unit tested; verified manually.

    `on_progress` is told about the audio download in steps of 10 percent.
    """

    def __init__(self, on_progress: Callable[[str], None] | None = None) -> None:
        self._on_progress = on_progress or (lambda message: None)
        self._info_cache: dict[str, dict[str, Any]] = {}

    def _info(self, video_id: str) -> dict[str, Any]:
        if video_id not in self._info_cache:
            try:
                with yt_dlp.YoutubeDL(_YDL_OPTIONS) as ydl:
                    # process=False skips format selection, which can fail
                    # and would otherwise break metadata extraction.
                    info = ydl.extract_info(
                        f"https://www.youtube.com/watch?v={video_id}",
                        download=False,
                        process=False,
                    )
            except yt_dlp.utils.DownloadError as error:
                raise VideoSourceError(str(error)) from error
            if not isinstance(info, dict):
                raise VideoSourceError("yt-dlp returned no information")
            self._info_cache[video_id] = info
        return self._info_cache[video_id]

    @_adapter_contract("read Video information")
    def get_metadata(self, video_id: str) -> VideoMetadata:
        info = self._info(video_id)
        return VideoMetadata(
            video_id=video_id,
            title=info.get("title") or video_id,
            channel=info.get("channel") or info.get("uploader") or "unknown",
            duration_seconds=int(info.get("duration") or 0),
            original_language=_original_language(info),
        )

    @_adapter_contract("list caption tracks")
    def list_caption_tracks(self, video_id: str) -> list[CaptionTrack]:
        info = self._info(video_id)
        manual = [CaptionTrack(lang, True) for lang in info.get("subtitles") or {}]
        auto = [
            CaptionTrack(lang, False) for lang in info.get("automatic_captions") or {}
        ]
        return manual + auto

    @_adapter_contract("read captions")
    def get_caption_segments(self, video_id: str, track: CaptionTrack) -> list[Segment]:
        info = self._info(video_id)
        section = "subtitles" if track.is_manual else "automatic_captions"
        formats = (info.get(section) or {}).get(track.language) or []
        url = next(
            (f["url"] for f in formats if f.get("ext") == "json3" and f.get("url")),
            None,
        )
        if url is None:
            raise VideoSourceError(
                f"caption track {track.language!r} has no json3 format"
            )
        try:
            # Fetch through yt-dlp so its headers, cookies and networking
            # stack apply.
            with yt_dlp.YoutubeDL(_YDL_OPTIONS) as ydl:
                body = ydl.urlopen(url).read()
        except (yt_dlp.utils.YoutubeDLError, OSError) as error:
            raise VideoSourceError(f"could not download captions: {error}") from error
        if not body.strip():
            raise VideoSourceError("caption download was empty")
        return _parse_json3(body)

    def _download_hook(self) -> Callable[[dict[str, Any]], None]:
        percent = CoarsePercent(
            lambda value: self._on_progress(f"downloading audio: {value}%")
        )

        def hook(status: dict[str, Any]) -> None:
            if status.get("status") != "downloading":
                return
            total = status.get("total_bytes") or status.get("total_bytes_estimate")
            if total:
                percent.update(100 * (status.get("downloaded_bytes") or 0) / total)

        return hook

    @_adapter_contract("download audio")
    def download_audio(self, video_id: str, directory: Path) -> Path:
        options = {
            "logger": _QuietLogger(),
            "format": "bestaudio/best",
            # `paths` keeps the directory out of the output template, where a
            # `%` in it would be read as a template field.
            "paths": {"home": str(directory)},
            "outtmpl": "%(id)s.%(ext)s",
            "noplaylist": True,
            "progress_hooks": [self._download_hook()],
        }
        # Reuse the information already extracted for the metadata instead of
        # extracting again; process_ie_result may modify it, so pass a copy.
        info = copy.deepcopy(self._info(video_id))
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                result = ydl.process_ie_result(info, download=True)
        except yt_dlp.utils.YoutubeDLError as error:
            raise VideoSourceError(f"could not download audio: {error}") from error
        try:
            return Path(result["requested_downloads"][0]["filepath"])
        except (KeyError, IndexError, TypeError) as error:
            raise VideoSourceError(
                f"audio download reported no file: {error!r}"
            ) from error
