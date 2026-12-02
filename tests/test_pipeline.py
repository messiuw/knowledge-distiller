from datetime import date

from knowledge_distiller.models import (
    CaptionTrack,
    ResultStatus,
    Segment,
    VideoMetadata,
)
from knowledge_distiller.pipeline import Adapters, Options, distill
from knowledge_distiller.video_source import VideoSourceError

TODAY = date(2026, 12, 2)


class FakeVideoSource:
    """In-memory VideoSource offering whatever tracks a test adds."""

    def __init__(self):
        self.metadata: dict[str, VideoMetadata] = {}
        self.tracks: dict[str, dict[CaptionTrack, list[Segment]]] = {}
        self.broken: set[str] = set()
        self.broken_tracks: set[CaptionTrack] = set()

    def add(self, video_id, *, title="A Title", language="en", captions=None):
        """Add a Video; `captions` become its manual track in the original language."""
        self.metadata[video_id] = VideoMetadata(
            video_id, title, "A Channel", 600, language
        )
        self.tracks[video_id] = {}
        if captions is not None:
            self.add_track(video_id, language, captions)

    def add_track(self, video_id, language, segments, *, manual=True):
        self.tracks[video_id][CaptionTrack(language, manual)] = segments

    def get_metadata(self, video_id):
        if video_id in self.broken:
            raise VideoSourceError("video unavailable")
        return self.metadata[video_id]

    def list_caption_tracks(self, video_id):
        return list(self.tracks[video_id])

    def get_caption_segments(self, video_id, track):
        if track in self.broken_tracks:
            raise VideoSourceError("caption track has no json3 format")
        return self.tracks[video_id][track]


def run(source, urls, transcript_dir, **kwargs):
    return distill(
        urls,
        Options(),
        Adapters(video_source=source),
        transcript_dir=transcript_dir,
        today=TODAY,
        **kwargs,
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
    assert "no manual captions in the original language (en)" in result.message
    assert list(tmp_path.iterdir()) == []


def test_auto_generated_and_translated_captions_are_ignored(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", language="de")
    source.add_track("aaaaaaaaaaa", "de", [Segment(0, "auto")], manual=False)
    source.add_track("aaaaaaaaaaa", "de-orig", [Segment(0, "auto")], manual=False)
    source.add_track("aaaaaaaaaaa", "en", [Segment(0, "translated")], manual=False)
    source.add_track("aaaaaaaaaaa", "en", [Segment(0, "manual english")])

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path)

    assert result.status is ResultStatus.FAILED
    assert "original language (de)" in result.message
    assert "only in: en" in result.message
    assert list(tmp_path.iterdir()) == []


def test_manual_track_is_chosen_over_auto_track_in_same_language(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", language="de")
    source.add_track("aaaaaaaaaaa", "de", [Segment(0, "automatisch.")], manual=False)
    source.add_track("aaaaaaaaaaa", "de", [Segment(0, "manuell.")])

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path)

    assert result.status is ResultStatus.CREATED
    [file] = tmp_path.iterdir()
    assert "manuell." in file.read_text(encoding="utf-8")
    assert "automatisch." not in file.read_text(encoding="utf-8")


def test_regional_variant_matches_original_language(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", language="en")
    source.add_track("aaaaaaaaaaa", "en-US", [Segment(0, "Hi.")])

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path)

    assert result.status is ResultStatus.CREATED


def test_unknown_original_language_fails_saying_so(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", language=None, captions=[Segment(0, "x")])

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path)

    assert result.status is ResultStatus.FAILED
    assert "could not determine the original language" in result.message
    assert list(tmp_path.iterdir()) == []


def test_manual_track_without_text_fails_saying_so(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[])

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path)

    assert result.status is ResultStatus.FAILED
    assert "contain no text" in result.message
    assert list(tmp_path.iterdir()) == []


def test_unreadable_manual_track_reports_the_source_error(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "x")])
    source.broken_tracks.add(CaptionTrack("en", True))

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path)

    assert result.status is ResultStatus.FAILED
    assert result.message == "caption track has no json3 format"


def test_results_and_progress_are_reported_as_each_video_finishes(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "x")])
    seen = []
    steps = []

    results = run(
        source,
        [url("aaaaaaaaaaa"), "garbage"],
        tmp_path,
        on_result=seen.append,
        on_progress=lambda u, step: steps.append(step),
    )

    assert seen == results
    assert steps and "writing Transcript" in steps


def test_malformed_url_is_a_failed_result_not_a_crash(tmp_path):
    [result] = run(FakeVideoSource(), ["https://[youtube.com/watch?v=x"], tmp_path)

    assert result.status is ResultStatus.FAILED


def test_cjk_title_stays_within_file_name_byte_limit(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", title="日本語のタイトル" * 40, captions=[Segment(0, "x")])

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path)

    assert result.status is ResultStatus.CREATED
    [file] = tmp_path.iterdir()
    assert len((file.name + ".tmp").encode("utf-8")) <= 255


def test_paragraph_break_after_sentence_end_with_closing_quote(tmp_path):
    source = FakeVideoSource()
    source.add(
        "aaaaaaaaaaa",
        captions=[
            Segment(0, "Intro"),
            Segment(31, 'He said "stop."'),
            Segment(40, "Next"),
        ],
    )

    run(source, [url("aaaaaaaaaaa")], tmp_path)

    [file] = tmp_path.iterdir()
    assert '[00:00] Intro He said "stop."\n\n[00:40] Next' in file.read_text(
        encoding="utf-8"
    )
