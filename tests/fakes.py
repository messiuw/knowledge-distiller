import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from knowledge_distiller.pipeline import (
    DEFAULT_MAX_KEY_POINTS,
    DEFAULT_MIN_KEY_POINTS,
    CaptionTrack,
    Digest,
    DigestStoreError,
    Options,
    Segment,
    SummarizerError,
    TranscriberError,
    TranscriberResult,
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
    audio_error: str | None = None
    crashing: set[str] = field(default_factory=set)
    fetched_captions: list[CaptionTrack] = field(default_factory=list)
    downloaded_audio: list[Path] = field(default_factory=list)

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
        if video_id in self.crashing:
            raise RuntimeError(f"adapter bug for {video_id}")
        if video_id not in self.videos:
            raise VideoSourceError(f"Video {video_id} is unavailable")
        return self.videos[video_id]

    def fetch_captions(self, video_id: str, track: CaptionTrack) -> list[Segment]:
        self.fetched_captions.append(track)
        return self.captions[(video_id, track)]

    def download_audio(self, video_id: str, directory: Path) -> Path:
        if self.audio_error is not None:
            raise VideoSourceError(self.audio_error)
        audio = directory / f"{video_id}.m4a"
        audio.write_bytes(b"fake audio")
        self.downloaded_audio.append(audio)
        return audio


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
class FakeTranscriber:
    language: str = "de"
    segments: list[Segment] = field(default_factory=lambda: [Segment(0.0, "Hallo zusammen.")])
    error: str | None = None
    audio_existed: list[bool] = field(default_factory=list)

    def transcribe(self, audio: Path) -> TranscriberResult:
        self.audio_existed.append(audio.exists())
        if self.error is not None:
            raise TranscriberError(self.error)
        return TranscriberResult(language=self.language, segments=self.segments)


@dataclass
class FakeDigestStore:
    error: str | None = None
    digests: list[Digest] = field(default_factory=list)
    created: list[str] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)

    def create(self, digest: Digest) -> None:
        if self.error is not None:
            raise DigestStoreError(self.error)
        self.digests.append(digest)
        self.created.append(digest.video_id)

    def replace(self, digest: Digest) -> None:
        if self.error is not None:
            raise DigestStoreError(self.error)
        self.digests = [d for d in self.digests if d.video_id != digest.video_id]
        self.digests.append(digest)
        self.replaced.append(digest.video_id)


def cache_dir_for(transcript_dir: Path) -> Path:
    """A cache directory next to transcript_dir, so it never shows up in the Transcript folder."""
    return transcript_dir.parent / f"{transcript_dir.name}-cache"


def run(
    source: FakeVideoSource,
    transcript_dir: Path,
    *urls: str,
    transcriber: FakeTranscriber | None = None,
    summarizer: FakeSummarizer | None = None,
    digest_store: FakeDigestStore | None = None,
    transcribe: bool = False,
    force: bool = False,
    cache_dir: Path | None = None,
    min_key_points: int = DEFAULT_MIN_KEY_POINTS,
    max_key_points: int = DEFAULT_MAX_KEY_POINTS,
    progress: list[str] | None = None,
) -> list[VideoResult]:
    messages = progress if progress is not None else []
    return distill(
        list(urls),
        Options(
            transcribe=transcribe,
            force=force,
            min_key_points=min_key_points,
            max_key_points=max_key_points,
        ),
        video_source=source,
        transcriber=transcriber or FakeTranscriber(),
        summarizer=summarizer or FakeSummarizer(),
        digest_store=digest_store or FakeDigestStore(),
        transcript_dir=transcript_dir,
        cache_dir=cache_dir or cache_dir_for(transcript_dir),
        today=TODAY,
        progress=messages.append,
    )
