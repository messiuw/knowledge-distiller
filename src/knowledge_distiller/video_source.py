"""VideoSource adapter: narrow interface plus the yt-dlp implementation."""

import json
import urllib.request
from typing import Any, Protocol

import yt_dlp

from knowledge_distiller.models import Segment, VideoMetadata


class VideoSourceError(Exception):
    """The Video could not be read from its source."""


class VideoSource(Protocol):
    def get_metadata(self, video_id: str) -> VideoMetadata:
        """Resolve the metadata of a Video. Raises VideoSourceError."""
        ...

    def get_manual_captions(self, video_id: str) -> list[Segment] | None:
        """Manual captions in the Video's original language, or None.

        Auto-generated and translated captions are never returned.
        """
        ...


def _same_language(a: str, b: str) -> bool:
    return a.lower().split("-")[0] == b.lower().split("-")[0]


def pick_manual_caption_url(info: dict[str, Any]) -> str | None:
    """Find the json3 URL of the manual caption track in the original language.

    yt-dlp lists manual captions under `subtitles` and auto-generated ones
    under `automatic_captions`; only the former is consulted.
    """
    language = info.get("language")
    if not language:
        return None
    for track_language, formats in (info.get("subtitles") or {}).items():
        if not _same_language(track_language, language):
            continue
        for fmt in formats:
            if fmt.get("ext") == "json3" and fmt.get("url"):
                return fmt["url"]
    return None


def parse_json3(raw: str) -> list[Segment]:
    """Parse a YouTube json3 caption document into timestamped segments."""
    segments = []
    for event in json.loads(raw).get("events", []):
        text = "".join(seg.get("utf8", "") for seg in event.get("segs", []))
        text = " ".join(text.split())
        if text:
            segments.append(Segment(event.get("tStartMs", 0) / 1000, text))
    return segments


class YtDlpVideoSource:
    """VideoSource backed by yt-dlp. Not unit tested; verified manually."""

    def __init__(self) -> None:
        self._info_cache: dict[str, dict[str, Any]] = {}

    def _info(self, video_id: str) -> dict[str, Any]:
        if video_id not in self._info_cache:
            options = {"quiet": True, "no_warnings": True, "skip_download": True}
            try:
                with yt_dlp.YoutubeDL(options) as ydl:
                    info = ydl.extract_info(
                        f"https://www.youtube.com/watch?v={video_id}", download=False
                    )
            except yt_dlp.utils.DownloadError as error:
                raise VideoSourceError(str(error)) from error
            self._info_cache[video_id] = info
        return self._info_cache[video_id]

    def get_metadata(self, video_id: str) -> VideoMetadata:
        info = self._info(video_id)
        return VideoMetadata(
            video_id=video_id,
            title=info.get("title") or video_id,
            channel=info.get("channel") or info.get("uploader") or "unknown",
            duration_seconds=int(info.get("duration") or 0),
            original_language=info.get("language"),
        )

    def get_manual_captions(self, video_id: str) -> list[Segment] | None:
        url = pick_manual_caption_url(self._info(video_id))
        if url is None:
            return None
        try:
            with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310
                return parse_json3(response.read().decode("utf-8"))
        except (OSError, ValueError) as error:
            raise VideoSourceError(f"could not download captions: {error}") from error
