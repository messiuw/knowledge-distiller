"""VideoSource backed by yt-dlp."""

import json
from collections.abc import Mapping

import yt_dlp
from yt_dlp.networking.exceptions import RequestError
from yt_dlp.utils import DownloadError

from knowledge_distiller.pipeline import CaptionTrack, Segment, VideoMetadata, VideoSourceError

YtDlpInfo = Mapping[str, object]

_NON_CAPTION_TRACKS = {"live_chat"}
_ORIGINAL_SUFFIX = "-orig"


class YtDlpVideoSource:
    def __init__(self) -> None:
        self._ydl = yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True})
        self._infos: dict[str, YtDlpInfo] = {}

    def fetch_metadata(self, video_id: str) -> VideoMetadata:
        info = self._info(video_id)
        manual = _caption_formats(info, "subtitles")
        automatic = _caption_formats(info, "automatic_captions")
        tracks = [CaptionTrack(language, automatic=False) for language in manual]
        tracks += [CaptionTrack(language, automatic=True) for language in automatic]
        language = info.get("language")
        return VideoMetadata(
            video_id=video_id,
            title=str(info.get("title") or video_id),
            channel=str(info.get("channel") or info.get("uploader") or "Unknown channel"),
            duration_seconds=_as_int(info.get("duration")),
            language=language if isinstance(language, str) else _original_language(automatic),
            caption_tracks=tracks,
        )

    def fetch_captions(self, video_id: str, track: CaptionTrack) -> list[Segment]:
        info = self._info(video_id)
        key = "automatic_captions" if track.automatic else "subtitles"
        formats = _caption_formats(info, key).get(track.language, [])
        url = next((f.get("url") for f in formats if f.get("ext") == "json3"), None)
        if not isinstance(url, str):
            raise VideoSourceError(f"No json3 captions for language {track.language}")
        try:
            data = json.loads(self._ydl.urlopen(url).read())
        except (RequestError, json.JSONDecodeError) as error:
            raise VideoSourceError(f"Could not download captions: {error}") from error
        return _parse_json3(data)

    def _info(self, video_id: str) -> YtDlpInfo:
        if video_id not in self._infos:
            url = f"https://www.youtube.com/watch?v={video_id}"
            try:
                info = self._ydl.extract_info(url, download=False)
            except DownloadError as error:
                raise VideoSourceError(f"Could not resolve Video {video_id}: {error}") from error
            if not isinstance(info, Mapping):
                raise VideoSourceError(f"Could not resolve Video {video_id}")
            self._infos[video_id] = info
        return self._infos[video_id]


def _caption_formats(info: YtDlpInfo, key: str) -> dict[str, list[Mapping[str, object]]]:
    tracks = info.get(key)
    if not isinstance(tracks, Mapping):
        return {}
    return {
        language: [f for f in formats if isinstance(f, Mapping)]
        for language, formats in tracks.items()
        if language not in _NON_CAPTION_TRACKS and isinstance(formats, list)
    }


def _original_language(automatic: Mapping[str, object]) -> str | None:
    """YouTube marks the auto-caption track in the spoken language with an '-orig' suffix."""
    for language in automatic:
        if language.endswith(_ORIGINAL_SUFFIX):
            return language.removesuffix(_ORIGINAL_SUFFIX)
    return None


def _as_int(value: object) -> int:
    return int(value) if isinstance(value, int | float) else 0


def _parse_json3(data: Mapping[str, object]) -> list[Segment]:
    events = data.get("events")
    if not isinstance(events, list):
        raise VideoSourceError("Captions have an unexpected format")
    segments = []
    for event in events:
        segs = event.get("segs") if isinstance(event, Mapping) else None
        if not isinstance(segs, list):
            continue
        text = "".join(str(seg.get("utf8", "")) for seg in segs if isinstance(seg, Mapping))
        segments.append(Segment(start=_as_int(event.get("tStartMs")) / 1000, text=text))
    return segments
