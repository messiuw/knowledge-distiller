"""Extracts the Video ID from the URL forms YouTube uses."""

import re
from urllib.parse import parse_qs, urlparse

_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}
_PATH_PREFIXES = ("shorts", "embed", "live", "v")


def extract_video_id(url: str) -> str | None:
    """Return the Video ID of a YouTube URL, or None if the URL is not a YouTube Video URL."""
    url = url.strip()
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or parsed.hostname is None:
        return None
    host = parsed.hostname.removeprefix("www.")
    path_parts = [part for part in parsed.path.split("/") if part]

    candidate: str | None = None
    if host == "youtu.be":
        if len(path_parts) == 1:
            candidate = path_parts[0]
    elif host in _YOUTUBE_HOSTS:
        if path_parts == ["watch"]:
            values = parse_qs(parsed.query).get("v", [])
            candidate = values[0] if len(values) == 1 else None
        elif len(path_parts) == 2 and path_parts[0] in _PATH_PREFIXES:
            candidate = path_parts[1]

    if candidate is not None and _VIDEO_ID.match(candidate):
        return candidate
    return None
