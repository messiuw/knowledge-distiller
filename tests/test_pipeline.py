from datetime import date

import pytest

from knowledge_distiller.models import ResultStatus, Segment, VideoMetadata
from knowledge_distiller.pipeline import distill
from knowledge_distiller.video_source import VideoSourceError

TODAY = date(2026, 12, 2)


class FakeVideoSource:
    """In-memory VideoSource. Videos without captions return None."""

    def __init__(self):
        self.metadata: dict[str, VideoMetadata] = {}
        self.captions: dict[str, list[Segment]] = {}
        self.broken: set[str] = set()

    def add(self, video_id, *, title="A Title", language="en", captions=None):
        self.metadata[video_id] = VideoMetadata(
            video_id, title, "A Channel", 600, language
        )
        if captions is not None:
            self.captions[video_id] = captions

    def get_metadata(self, video_id):
        if video_id in self.broken:
            raise VideoSourceError("video unavailable")
        return self.metadata[video_id]

    def get_manual_captions(self, video_id):
        return self.captions.get(video_id)


def run(source, urls, transcript_dir):
    return distill(
        urls, video_source=source, transcript_dir=transcript_dir, today=TODAY
    )


def url(video_id):
    return f"https://www.youtube.com/watch?v={video_id}"


def test_creates_transcript_file_with_header_and_timestamped_paragraphs(tmp_path):
    source = FakeVideoSource()
    source.add(
        "aaaaaaaaaaa",
        title="Hello World",
        captions=[
            Segment(0, "Welcome to the show."),
            Segment(12.4, "Today we talk."),
            Segment(35, "First topic."),
            Segment(3725, "Much later."),
        ],
    )

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path)

    assert result.status is ResultStatus.CREATED
    assert result.video_id == "aaaaaaaaaaa"
    files = list(tmp_path.iterdir())
    assert [f.name for f in files] == ["2026-12-02 Hello World [aaaaaaaaaaa].md"]
    assert files[0].read_text(encoding="utf-8") == (
        "# Hello World\n"
        "\n"
        "- Channel: A Channel\n"
        "- URL: https://www.youtube.com/watch?v=aaaaaaaaaaa\n"
        "- Language: en\n"
        "- Source: captions\n"
        "\n"
        "[00:00] Welcome to the show. Today we talk. First topic.\n"
        "\n"
        "[1:02:05] Much later.\n"
    )


def test_creates_transcript_folder_if_missing(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "Hi.")])
    target = tmp_path / "Knowledge Distiller" / "Transcripts"

    [result] = run(source, [url("aaaaaaaaaaa")], target)

    assert result.status is ResultStatus.CREATED
    assert len(list(target.iterdir())) == 1


def test_title_is_sanitized_for_file_name(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", title='What? A/B: "test" <1>', captions=[Segment(0, "x")])

    run(source, [url("aaaaaaaaaaa")], tmp_path)

    [file] = tmp_path.iterdir()
    assert file.name == "2026-12-02 What A B test 1 [aaaaaaaaaaa].md"


def test_video_without_suitable_captions_fails_and_writes_nothing(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa")  # only auto-generated / translated captions exist

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path)

    assert result.status is ResultStatus.FAILED
    assert "captions" in result.message
    assert list(tmp_path.iterdir()) == []


def test_video_source_error_is_a_failed_result(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "x")])
    source.broken.add("aaaaaaaaaaa")

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path)

    assert result.status is ResultStatus.FAILED
    assert result.message == "video unavailable"
    assert list(tmp_path.iterdir()) == []


def test_invalid_url_is_a_failed_result(tmp_path):
    [result] = run(FakeVideoSource(), ["https://example.com/nope"], tmp_path)

    assert result.status is ResultStatus.FAILED
    assert result.video_id is None
    assert "not a YouTube URL" in result.message


def test_mixed_batch_returns_one_result_per_url_in_order(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", title="Good", captions=[Segment(0, "x")])
    source.add("bbbbbbbbbbb")

    results = run(source, [url("aaaaaaaaaaa"), "garbage", url("bbbbbbbbbbb")], tmp_path)

    assert [r.status for r in results] == [
        ResultStatus.CREATED,
        ResultStatus.FAILED,
        ResultStatus.FAILED,
    ]
    assert [f.name for f in tmp_path.iterdir()] == ["2026-12-02 Good [aaaaaaaaaaa].md"]


def test_unwritable_transcript_folder_is_a_failed_result(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "x")])

    [result] = run(source, [url("aaaaaaaaaaa")], blocker / "sub")

    assert result.status is ResultStatus.FAILED
    assert "could not write Transcript" in result.message


@pytest.mark.parametrize("seconds,expected", [(59, "00:59"), (3600, "1:00:00")])
def test_long_videos_use_hour_timestamps(tmp_path, seconds, expected):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(seconds, "x")])

    run(source, [url("aaaaaaaaaaa")], tmp_path)

    [file] = tmp_path.iterdir()
    assert f"[{expected}] x" in file.read_text(encoding="utf-8")
