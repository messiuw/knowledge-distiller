"""Local cache of finished Transcripts, keyed by Video ID.

A Transcript is expensive to produce (Whisper), so it is cached as soon as it
is obtained and kept until the Video is fully distilled. Only the Transcript
itself is cached (segments, language, source); Video metadata is not, because
the pipeline fetches it from the VideoSource on every run anyway (cheap, and
the title in the file name stays current).
"""

import json
from dataclasses import dataclass
from pathlib import Path

from knowledge_distiller.files import write_atomically
from knowledge_distiller.models import Segment, TranscriptSource

_FORMAT_VERSION = 1


class TranscriptCacheError(Exception):
    """A cache entry exists but cannot be read or is not valid."""


@dataclass(frozen=True)
class CachedTranscript:
    segments: list[Segment]
    language: str
    source: TranscriptSource


class TranscriptCache:
    """One JSON file `<video-id>.json` per Video in a plain directory."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def _path(self, video_id: str) -> Path:
        return self._directory / f"{video_id}.json"

    def store(self, video_id: str, transcript: CachedTranscript) -> None:
        """Write the entry atomically. Raises OSError on failure."""
        data = {
            "version": _FORMAT_VERSION,
            "video_id": video_id,
            "language": transcript.language,
            "source": transcript.source.name,
            "segments": [
                {"start_seconds": s.start_seconds, "text": s.text}
                for s in transcript.segments
            ],
        }
        write_atomically(self._path(video_id), json.dumps(data, ensure_ascii=False))

    def load(self, video_id: str) -> CachedTranscript | None:
        """The cached Transcript, or None if there is no entry.

        Raises TranscriptCacheError if the entry is unreadable or invalid.
        """
        path = self._path(video_id)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError) as error:
            raise TranscriptCacheError(f"{path}: {error}") from error
        try:
            return _parse(text, video_id)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise TranscriptCacheError(f"{path}: invalid entry ({error!r})") from error

    def remove(self, video_id: str) -> None:
        """Delete the entry if present. Raises OSError on failure."""
        self._path(video_id).unlink(missing_ok=True)


def _parse(text: str, video_id: str) -> CachedTranscript:
    data = json.loads(text)
    if data["version"] != _FORMAT_VERSION or data["video_id"] != video_id:
        raise ValueError("unexpected version or Video ID")
    language = data["language"]
    if not isinstance(language, str) or not language:
        raise ValueError("missing language")
    segments = [
        Segment(_number(item["start_seconds"]), _string(item["text"]))
        for item in data["segments"]
    ]
    if not segments:
        raise ValueError("no segments")
    return CachedTranscript(segments, language, TranscriptSource[data["source"]])


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError("start_seconds is not a number")
    return value


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("text is not a string")
    return value
