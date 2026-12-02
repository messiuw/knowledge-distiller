"""Extraction of the Video ID from the supported YouTube URL forms."""

import re
from urllib.parse import parse_qs, urlparse

_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_YOUTUBE_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com"}
_PATH_PREFIXES = ("shorts", "embed", "live", "v")


class InvalidVideoUrl(ValueError):
    """Raised when a string is not a URL of a single YouTube Video."""


def extract_video_id(url: str) -> str:
    """Return the Video ID of `url`, whichever supported URL form it uses."""
    text = url.strip()
    if "://" not in text:
        text = "https://" + text
    try:
        parsed = urlparse(text)
        host = (parsed.hostname or "").lower().removeprefix("www.")
        parsed.port  # noqa: B018 - raises ValueError for a malformed port
    except ValueError as error:
        raise InvalidVideoUrl(f"malformed URL: {url!r} ({error})") from error
    if parsed.scheme not in ("http", "https"):
        raise InvalidVideoUrl(f"not an http(s) URL: {url!r}")
    segments = [s for s in parsed.path.split("/") if s]

    candidate: str | None = None
    if host == "youtu.be":
        candidate = segments[0] if segments else None
    elif host in _YOUTUBE_HOSTS or host == "youtube-nocookie.com":
        if parsed.path.rstrip("/") == "/watch":
            candidate = parse_qs(parsed.query).get("v", [None])[0]
        elif len(segments) >= 2 and segments[0] in _PATH_PREFIXES:
            candidate = segments[1]
    else:
        raise InvalidVideoUrl(f"not a YouTube URL: {url!r}")

    if candidate is None or not _VIDEO_ID.fullmatch(candidate):
        raise InvalidVideoUrl(f"no valid Video ID found in URL: {url!r}")
    return candidate
