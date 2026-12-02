from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pytest

from knowledge_distiller.pipeline import (
    CaptionTrack,
    Segment,
    VideoMetadata,
    VideoResult,
    VideoSourceError,
    VideoStatus,
    distill,
)

TODAY = date(2026, 12, 2)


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
        language: str | None = "en",
        tracks: dict[CaptionTrack, list[Segment]] | None = None,
    ) -> None:
        tracks = tracks or {}
        self.videos[video_id] = VideoMetadata(
            video_id=video_id,
            title=title,
            channel=channel,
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


MANUAL_EN = CaptionTrack(language="en", automatic=False)


def run(source: FakeVideoSource, transcript_dir: Path, *urls: str) -> list[VideoResult]:
    return distill(list(urls), video_source=source, transcript_dir=transcript_dir, today=TODAY)


def test_writes_transcript_file_from_manual_captions_in_original_language(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add(
        "dQw4w9WgXcQ",
        title="Never Gonna Give You Up",
        channel="Rick Astley",
        tracks={MANUAL_EN: [Segment(0.0, "We're no strangers to love.")]},
    )

    [result] = run(source, tmp_path, "https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    assert result.status is VideoStatus.CREATED
    expected = tmp_path / "2026-12-02 Never Gonna Give You Up [dQw4w9WgXcQ].md"
    assert result.transcript_file == expected
    assert [p.name for p in tmp_path.iterdir()] == [expected.name]
    assert expected.read_text() == (
        "# Never Gonna Give You Up\n"
        "\n"
        "- Channel: Rick Astley\n"
        "- URL: https://www.youtube.com/watch?v=dQw4w9WgXcQ\n"
        "- Language: en\n"
        "- Source: captions\n"
        "\n"
        "## Transcript\n"
        "\n"
        "[00:00] We're no strangers to love.\n"
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com/watch?v=dQw4w9WgXcQ",
        "http://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?feature=share&v=dQw4w9WgXcQ&list=PL123&index=2",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ?si=abcdef&t=42",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "https://youtube.com/shorts/dQw4w9WgXcQ?feature=share",
        "https://www.youtube.com/embed/dQw4w9WgXcQ?start=10",
        "https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ",
        "https://www.youtube.com/live/dQw4w9WgXcQ",
        "https://m.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://music.youtube.com/watch?v=dQw4w9WgXcQ",
        "  https://www.youtube.com/watch?v=dQw4w9WgXcQ  ",
    ],
)
def test_accepts_all_common_youtube_url_forms(tmp_path: Path, url: str) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hello.")]})

    [result] = run(source, tmp_path, url)

    assert result.status is VideoStatus.CREATED
    assert result.video_id == "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "url",
    [
        "not a url",
        "",
        "https://vimeo.com/123456789",
        "https://www.youtube.com/",
        "https://www.youtube.com/watch?v=tooShort",
        "https://www.youtube.com/playlist?list=PL1234567890",
        "https://www.youtube.com/@SomeChannel",
        "https://evil-youtube.com/watch?v=dQw4w9WgXcQ",
        "ftp://www.youtube.com/watch?v=dQw4w9WgXcQ",
    ],
)
def test_rejects_invalid_or_non_youtube_urls(tmp_path: Path, url: str) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hello.")]})

    [result] = run(source, tmp_path, url)

    assert result.status is VideoStatus.FAILED
    assert result.reason == "Not a YouTube Video URL"
    assert list(tmp_path.iterdir()) == []


NO_CAPTIONS_REASON = "No manual captions in the Video's original language"


@pytest.mark.parametrize(
    "tracks",
    [
        pytest.param({}, id="no captions at all"),
        pytest.param(
            {CaptionTrack("en", automatic=True): [Segment(0.0, "auto")]},
            id="only auto-generated captions",
        ),
        pytest.param(
            {CaptionTrack("de", automatic=False): [Segment(0.0, "Übersetzung")]},
            id="only a translation",
        ),
    ],
)
def test_fails_without_manual_captions_in_original_language(
    tmp_path: Path, tracks: dict[CaptionTrack, list[Segment]]
) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", language="en", tracks=tracks)

    [result] = run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ")

    assert result.status is VideoStatus.FAILED
    assert result.reason == NO_CAPTIONS_REASON
    assert list(tmp_path.iterdir()) == []


def test_fails_when_original_language_is_unknown(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", language=None, tracks={MANUAL_EN: [Segment(0.0, "Hello.")]})

    [result] = run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ")

    assert result.status is VideoStatus.FAILED
    assert result.reason == "Original language of the Video is unknown"
    assert list(tmp_path.iterdir()) == []


def test_uses_manual_original_language_captions_among_auto_and_translated_ones(
    tmp_path: Path,
) -> None:
    source = FakeVideoSource()
    source.add(
        "dQw4w9WgXcQ",
        language="en",
        tracks={
            CaptionTrack("en", automatic=True): [Segment(0.0, "auto generated")],
            CaptionTrack("de", automatic=False): [Segment(0.0, "Übersetzung")],
            CaptionTrack("en-US", automatic=False): [Segment(0.0, "Original words.")],
        },
    )

    [result] = run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ")

    assert result.status is VideoStatus.CREATED
    assert result.transcript_file is not None
    content = result.transcript_file.read_text()
    assert "- Language: en-US\n" in content
    assert "[00:00] Original words.\n" in content
    assert "auto generated" not in content
    assert "Übersetzung" not in content


def transcript_body(path: Path | None) -> str:
    assert path is not None
    return path.read_text().split("## Transcript\n\n", 1)[1]


def test_groups_captions_into_timestamped_paragraphs(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add(
        "dQw4w9WgXcQ",
        tracks={
            MANUAL_EN: [
                Segment(0.0, "Hello and welcome."),
                Segment(5.2, "Today we talk\nabout  sleep."),
                Segment(12.0, "   "),
                Segment(31.4, "First point."),
                Segment(40.0, "It is"),
                Segment(65.0, "important"),
                Segment(95.9, "really."),
                Segment(3725.0, "Late remark."),
            ]
        },
    )

    [result] = run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ")

    assert transcript_body(result.transcript_file) == (
        "[00:00] Hello and welcome. Today we talk about sleep.\n"
        "\n"
        "[00:31] First point. It is important\n"
        "\n"
        "[01:35] really.\n"
        "\n"
        "[1:02:05] Late remark.\n"
    )


@pytest.mark.parametrize(
    ("title", "file_title"),
    [
        ('AC/DC: Live? <Best> "Of" | 2024', "AC DC Live Best Of 2024"),
        ("Back\\slash * star", "Back slash star"),
        ("Ends with dots...", "Ends with dots"),
        ("Line\nbreak\ttab", "Line break tab"),
        ("???", "Untitled"),
        ("x" * 200, "x" * 120),
    ],
)
def test_sanitizes_title_in_transcript_file_name(
    tmp_path: Path, title: str, file_title: str
) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", title=title, tracks={MANUAL_EN: [Segment(0.0, "Hello.")]})

    [result] = run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ")

    assert result.transcript_file == tmp_path / f"2026-12-02 {file_title} [dQw4w9WgXcQ].md"
    assert result.transcript_file.exists()


def test_reports_unavailable_video_as_failed(tmp_path: Path) -> None:
    source = FakeVideoSource()

    [result] = run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ")

    assert result.status is VideoStatus.FAILED
    assert result.video_id == "dQw4w9WgXcQ"
    assert result.reason == "Video dQw4w9WgXcQ is unavailable"
    assert list(tmp_path.iterdir()) == []


def test_creates_missing_transcript_folder(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hello.")]})
    transcript_dir = tmp_path / "Knowledge Distiller" / "Transcripts"

    [result] = run(source, transcript_dir, "https://youtu.be/dQw4w9WgXcQ")

    assert result.status is VideoStatus.CREATED
    assert [p.name for p in transcript_dir.iterdir()] == ["2026-12-02 Some Title [dQw4w9WgXcQ].md"]


def test_reports_unwritable_transcript_folder_as_failed(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hello.")]})
    blocking_file = tmp_path / "Transcripts"
    blocking_file.write_text("not a folder")

    [result] = run(source, blocking_file, "https://youtu.be/dQw4w9WgXcQ")

    assert result.status is VideoStatus.FAILED
    assert result.reason is not None
    assert result.reason.startswith("Could not write Transcript file:")
    assert [p.name for p in tmp_path.iterdir()] == ["Transcripts"]
