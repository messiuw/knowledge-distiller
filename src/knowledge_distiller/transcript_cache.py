"""Local cache of finished Transcripts, keyed by Video ID.

A Transcript is expensive to produce (Whisper), so it is cached as soon as it
is obtained and kept until the Video is fully distilled. Only the Transcript
itself is cached (segments, language, source, and the Whisper model for a
Whisper Transcript); Video metadata is not, because
the pipeline fetches it from the VideoSource on every run anyway (cheap, and
the title in the file name stays current).
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

from knowledge_distiller.files import write_atomically
from knowledge_distiller.models import Segment, TranscriptSource

# Entries of another version are ignored like corrupt ones.
_FORMAT_VERSION = 2


class TranscriptCacheError(Exception):
    """A cache entry exists but cannot be read or is not valid."""


@dataclass(frozen=True)
class CachedTranscript:
    segments: list[Segment]
    language: str
    source: TranscriptSource
    # The Whisper model that produced a Whisper Transcript, else None.
    whisper_model: str | None = None


class TranscriptCache:
    """One JSON file `<video-id>.json` per Video in a plain directory."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def _path(self, video_id: str) -> Path:
        return self._directory / f"{video_id}.json"

    def store(self, video_id: str, transcript: CachedTranscript) -> None:
        """Write the entry atomically. Raises OSError on failure, ValueError if
        a timestamp is not a finite number."""
        data = {
            "version": _FORMAT_VERSION,
            "video_id": video_id,
            "language": transcript.language,
            "source": transcript.source.name,
            "whisper_model": transcript.whisper_model,
            "segments": [
                {"start_seconds": s.start_seconds, "text": s.text}
                for s in transcript.segments
            ],
        }
        write_atomically(
            self._path(video_id), json.dumps(data, ensure_ascii=False, allow_nan=False)
        )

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

    def has_entry(self, video_id: str) -> bool:
        """Whether a file for the Video exists, valid or not."""
        return self._path(video_id).exists()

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
    source = TranscriptSource[data["source"]]
    whisper_model = data["whisper_model"]
    if source is TranscriptSource.WHISPER:
        if not isinstance(whisper_model, str) or not whisper_model:
            raise ValueError("missing Whisper model")
    elif whisper_model is not None:
        raise ValueError("Whisper model given for a captions Transcript")
    return CachedTranscript(segments, language, source, whisper_model)


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError("start_seconds is not a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("start_seconds is not a finite, non-negative number")
    return value


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("text is not a string")
    return value
