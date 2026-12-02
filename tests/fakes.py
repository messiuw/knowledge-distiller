"""In-memory fakes for the Summarizer and DigestStore adapters."""

from knowledge_distiller.digest_store import DigestStoreError
from knowledge_distiller.summarizer import SummarizerError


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
    """Records Digests in memory; fails on write if `error` is set."""

    def __init__(self, error=None):
        self.error = error
        self.digests = {}

    def exists(self, video_id):
        return video_id in self.digests

    def create(self, video_id, title, body_html):
        if self.error:
            raise DigestStoreError(self.error)
        self.digests[video_id] = (title, body_html)

    def replace(self, video_id, title, body_html):
        self.create(video_id, title, body_html)
