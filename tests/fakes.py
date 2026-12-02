import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from knowledge_distiller.pipeline import (
    CaptionTrack,
    Digest,
    DigestStoreError,
    Segment,
    SummarizerError,
    VideoMetadata,
    VideoResult,
    VideoSourceError,
    distill,
)

TODAY = date(2026, 12, 2)
MANUAL_EN = CaptionTrack(language="en", automatic=False)


@dataclass
class FakeVideoSource:
    videos: dict[str, VideoMetadata] = field(default_factory=dict)
    captions: dict[tuple[str, CaptionTrack], list[Segment]] = field(default_factory=dict)

    def add(
        self,
        video_id: str,
        *,
        title: str = "Some Title",
        channel: str = "Some Channel",
        duration_seconds: int = 600,
        language: str | None = "en",
        tracks: dict[CaptionTrack, list[Segment]] | None = None,
    ) -> None:
        tracks = tracks or {}
        self.videos[video_id] = VideoMetadata(
            video_id=video_id,
            title=title,
            channel=channel,
            duration_seconds=duration_seconds,
            language=language,
            caption_tracks=list(tracks),
        )
        for track, segments in tracks.items():
            self.captions[(video_id, track)] = segments

    def fetch_metadata(self, video_id: str) -> VideoMetadata:
        if video_id not in self.videos:
            raise VideoSourceError(f"Video {video_id} is unavailable")
        return self.videos[video_id]

    def fetch_captions(self, video_id: str, track: CaptionTrack) -> list[Segment]:
        return self.captions[(video_id, track)]


def summary_output(
    summary: str = "Das Video erklärt etwas. Es zeigt, warum das wichtig ist.",
    key_points: list[tuple[str, str]] | None = None,
) -> str:
    if key_points is None:
        key_points = [(f"00:{10 * i:02d}", f"Kernaussage {i}.") for i in range(1, 6)]
    return json.dumps(
        {
            "summary": summary,
            "key_points": [{"start": start, "text": text} for start, text in key_points],
        },
        ensure_ascii=False,
    )


@dataclass
class FakeSummarizer:
    output: str = field(default_factory=summary_output)
    error: str | None = None
    transcripts: list[str] = field(default_factory=list)

    def summarize(self, metadata: VideoMetadata, transcript: str) -> str:
        self.transcripts.append(transcript)
        if self.error is not None:
            raise SummarizerError(self.error)
        return self.output


@dataclass
class FakeDigestStore:
    error: str | None = None
    digests: list[Digest] = field(default_factory=list)

    def create(self, digest: Digest) -> None:
        if self.error is not None:
            raise DigestStoreError(self.error)
        self.digests.append(digest)


def run(
    source: FakeVideoSource,
    transcript_dir: Path,
    *urls: str,
    summarizer: FakeSummarizer | None = None,
    digest_store: FakeDigestStore | None = None,
) -> list[VideoResult]:
    return distill(
        list(urls),
        video_source=source,
        summarizer=summarizer or FakeSummarizer(),
        digest_store=digest_store or FakeDigestStore(),
        transcript_dir=transcript_dir,
        today=TODAY,
    )
