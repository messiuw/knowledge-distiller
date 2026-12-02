"""In-memory fakes for the Summarizer, DigestStore and Transcriber adapters."""

from knowledge_distiller.digest_store import DigestStoreError
from knowledge_distiller.models import Segment, WhisperResult
from knowledge_distiller.summarizer import SummarizerError
from knowledge_distiller.transcriber import TranscriberError


def good_output(count=5):
    return {
        "summary": "Das Video erklärt etwas. Es hat eine Kernaussage.",
        "key_points": [
            {"start_seconds": i * 10, "text": f"Punkt {i}"} for i in range(count)
        ],
    }


class FakeSummarizer:
    def __init__(self, output=None, error=None):
        self.output = good_output() if output is None else output
        self.error = error
        self.calls = []

    def summarize(self, metadata, segments):
        self.calls.append((metadata, segments))
        if self.error:
            raise SummarizerError(self.error)
        return self.output


class FakeDigestStore:
    """Records Digests in memory (one list entry per note, so duplicates are
    visible); fails on write if `error` is set."""

    def __init__(self, error=None):
        self.error = error
        self.notes = []  # (video_id, title, body_html)

    @property
    def digests(self):
        return {video_id: (title, body) for video_id, title, body in self.notes}

    def exists(self, video_id):
        return any(note[0] == video_id for note in self.notes)

    def create(self, video_id, title, body_html):
        if self.error:
            raise DigestStoreError(self.error)
        self.notes.append((video_id, title, body_html))

    def replace(self, video_id, title, body_html):
        if self.error:
            raise DigestStoreError(self.error)
        self.notes = [n for n in self.notes if n[0] != video_id]
        self.notes.append((video_id, title, body_html))


class FakeTranscriber:
    """Returns a canned WhisperResult; records the audio files it was given and
    whether they existed at that time."""

    def __init__(self, segments=None, language="en", error=None, model="fake-model"):
        self.segments = [Segment(0, "Whisper text.")] if segments is None else segments
        self.language = language
        self.model = model
        self.error = error
        self.audio_files = []
        self.existed = []

    def transcribe(self, audio_file):
        self.audio_files.append(audio_file)
        self.existed.append(audio_file.exists())
        if self.error:
            raise TranscriberError(self.error)
        return WhisperResult(self.segments, self.language)
