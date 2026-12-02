from datetime import date

import pytest
from fakes import FakeDigestStore, FakeSummarizer, good_output

from knowledge_distiller.models import (
    CaptionTrack,
    ResultStatus,
    Segment,
    VideoMetadata,
)
from knowledge_distiller.pipeline import Adapters, Options, distill
from knowledge_distiller.summarizer import SummarizerError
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


def run(source, urls, transcript_dir, summarizer=None, store=None, **kwargs):
    return distill(
        urls,
        Options(),
        Adapters(
            video_source=source,
            summarizer=summarizer or FakeSummarizer(),
            digest_store=store or FakeDigestStore(),
        ),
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


def digest_for(video_id="aaaaaaaaaaa"):
    """A source with one captioned Video (duration 600s) and a fresh store."""
    source = FakeVideoSource()
    source.add(video_id, title="Hello <World>", captions=[Segment(0, "Hi.")])
    return source, FakeDigestStore()


def test_digest_has_metadata_summary_and_key_points_in_order(tmp_path):
    source, store = digest_for()
    summarizer = FakeSummarizer(
        {
            "summary": "Zusammenfassung <eins>.",
            "key_points": [
                {"start_seconds": 0, "text": "Erster & wichtig"},
                {"start_seconds": 75, "text": "Zweiter"},
                {"start_seconds": 3725, "text": "Dritter"},
                {"start_seconds": 4, "text": "Vierter"},
                {"start_seconds": 600, "text": "Fünfter"},
            ],
        }
    )
    source.metadata["aaaaaaaaaaa"] = VideoMetadata(
        "aaaaaaaaaaa", "Hello <World>", "A & Channel", 3800, "en"
    )

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path, summarizer, store)

    assert result.status is ResultStatus.CREATED
    title, body = store.digests["aaaaaaaaaaa"]
    assert title == "Hello <World>"
    watch = "https://www.youtube.com/watch?v=aaaaaaaaaaa"
    in_order = [
        "A &amp; Channel",
        f'<a href="{watch}">',
        "1:03:20",
        "2026-12-02</div>",
        "[aaaaaaaaaaa].md",
        "Zusammenfassung &lt;eins&gt;.",
        "Erster &amp; wichtig",
    ]
    positions = [body.index(part) for part in in_order]
    assert positions == sorted(positions)
    assert "2026-12-02 Hello World [aaaaaaaaaaa].md" in body
    assert f'<a href="{watch}&amp;t=75s">01:15</a> Zweiter' in body
    assert f'<a href="{watch}&amp;t=3725s">1:02:05</a> Dritter' in body
    assert f'<a href="{watch}&amp;t=0s">00:00</a> Erster' in body


def test_summarizer_receives_metadata_and_transcript_segments(tmp_path):
    source, store = digest_for()
    summarizer = FakeSummarizer()

    run(source, [url("aaaaaaaaaaa")], tmp_path, summarizer, store)

    [(metadata, segments)] = summarizer.calls
    assert metadata.video_id == "aaaaaaaaaaa"
    assert segments == [Segment(0, "Hi.")]


@pytest.mark.parametrize(
    "output",
    [
        "not an object",
        {"key_points": good_output()["key_points"]},
        {**good_output(), "summary": "  "},
        {**good_output(), "key_points": "x"},
        good_output(4),
        good_output(11),
        {**good_output(), "key_points": [{"start_seconds": 1}] * 5},
        {**good_output(), "key_points": [{"start_seconds": "5", "text": "x"}] * 5},
        {**good_output(), "key_points": [{"start_seconds": 1.5, "text": "x"}] * 5},
        {**good_output(), "key_points": [{"start_seconds": -1, "text": "x"}] * 5},
        {**good_output(), "key_points": [{"start_seconds": 601, "text": "x"}] * 5},
        {**good_output(), "key_points": ["x"] * 5},
    ],
)
def test_invalid_summarizer_output_fails_and_writes_nothing(tmp_path, output):
    source, store = digest_for()

    [result] = run(
        source, [url("aaaaaaaaaaa")], tmp_path, FakeSummarizer(output), store
    )

    assert result.status is ResultStatus.FAILED
    assert "invalid Summarizer output" in result.message
    assert store.digests == {}
    assert list(tmp_path.iterdir()) == []


def test_boundary_key_point_counts_and_times_are_valid(tmp_path):
    source, store = digest_for()
    output = good_output(10)
    output["key_points"][-1]["start_seconds"] = 600  # exactly the duration

    [result] = run(
        source, [url("aaaaaaaaaaa")], tmp_path, FakeSummarizer(output), store
    )

    assert result.status is ResultStatus.CREATED


def test_summarizer_failure_fails_and_writes_nothing(tmp_path):
    source, store = digest_for()

    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        tmp_path,
        FakeSummarizer(error="`claude` not found"),
        store,
    )

    assert result.status is ResultStatus.FAILED
    assert "`claude` not found" in result.message
    assert store.digests == {}
    assert list(tmp_path.iterdir()) == []


def test_digest_store_failure_writes_no_transcript_file(tmp_path):
    source, _ = digest_for()
    store = FakeDigestStore(error="Notes is not reachable")

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path, store=store)

    assert result.status is ResultStatus.FAILED
    assert "Notes is not reachable" in result.message
    assert list(tmp_path.iterdir()) == []


def test_digest_is_written_before_the_transcript_file(tmp_path):
    source, _ = digest_for()
    files_at_digest_time = []

    class ObservingStore(FakeDigestStore):
        def create(self, video_id, title, body_html):
            files_at_digest_time.append(list(tmp_path.iterdir()))
            super().create(video_id, title, body_html)

    store = ObservingStore()

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path, store=store)

    assert result.status is ResultStatus.CREATED
    assert files_at_digest_time == [[]]
    assert len(list(tmp_path.iterdir())) == 1


def test_digest_names_the_transcript_file_that_was_written(tmp_path):
    source, store = digest_for()

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path, store=store)

    [file] = tmp_path.iterdir()
    _, body = store.digests["aaaaaaaaaaa"]
    assert f"<b>Transkript:</b> {file.name}</div>" in body
    assert result.message == str(file)


def test_retry_after_transcript_write_failure_leaves_exactly_one_digest(tmp_path):
    source, store = digest_for()
    # A directory in the Transcript's place makes only the file write fail.
    blocker = tmp_path / "2026-12-02 Hello World [aaaaaaaaaaa].md"
    blocker.mkdir()

    [first] = run(source, [url("aaaaaaaaaaa")], tmp_path, store=store)

    assert first.status is ResultStatus.FAILED
    assert "could not write Transcript" in first.message
    assert "Digest was already written" in first.message
    assert len(store.notes) == 1

    blocker.rmdir()
    [second] = run(source, [url("aaaaaaaaaaa")], tmp_path, store=store)

    assert second.status is ResultStatus.CREATED
    assert len(store.notes) == 1
    assert blocker.is_file()


def test_unwritable_transcript_folder_fails_before_the_digest_is_written(tmp_path):
    source, store = digest_for()
    not_a_folder = tmp_path / "file"
    not_a_folder.write_text("x")

    [result] = run(source, [url("aaaaaaaaaaa")], not_a_folder, store=store)

    assert result.status is ResultStatus.FAILED
    assert "could not write Transcript" in result.message
    assert store.notes == []


def test_one_failing_summarizer_does_not_stop_the_other_videos(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "Hi.")])
    source.add("bbbbbbbbbbb", captions=[Segment(0, "Hi.")])

    class FlakySummarizer(FakeSummarizer):
        def summarize(self, metadata, segments):
            if metadata.video_id == "aaaaaaaaaaa":
                raise SummarizerError("claude is down")
            return super().summarize(metadata, segments)

    store = FakeDigestStore()

    results = run(
        source,
        [url("aaaaaaaaaaa"), url("bbbbbbbbbbb")],
        tmp_path,
        FlakySummarizer(),
        store,
    )

    assert [r.status for r in results] == [ResultStatus.FAILED, ResultStatus.CREATED]
    assert "claude is down" in results[0].message
    assert list(store.digests) == ["bbbbbbbbbbb"]
    assert [f.name for f in tmp_path.iterdir()] == [
        "2026-12-02 A Title [bbbbbbbbbbb].md"
    ]


def test_key_points_are_listed_by_start_time(tmp_path):
    source, store = digest_for()
    output = good_output()
    output["key_points"] = [
        {"start_seconds": s, "text": f"P{s}"} for s in (300, 10, 200, 0, 100)
    ]

    run(source, [url("aaaaaaaaaaa")], tmp_path, FakeSummarizer(output), store)

    _, body = store.digests["aaaaaaaaaaa"]
    positions = [body.index(f"P{s}<") for s in (0, 10, 100, 200, 300)]
    assert positions == sorted(positions)


def test_unknown_duration_is_shown_as_unbekannt(tmp_path):
    source, store = digest_for()
    source.metadata["aaaaaaaaaaa"] = VideoMetadata("aaaaaaaaaaa", "T", "C", 0, "en")

    run(source, [url("aaaaaaaaaaa")], tmp_path, store=store)

    _, body = store.digests["aaaaaaaaaaa"]
    assert "<b>Dauer:</b> unbekannt</div>" in body


def test_empty_title_falls_back_to_the_video_id_for_the_note(tmp_path):
    source, store = digest_for()
    source.metadata["aaaaaaaaaaa"] = VideoMetadata("aaaaaaaaaaa", "  ", "C", 600, "en")

    run(source, [url("aaaaaaaaaaa")], tmp_path, store=store)

    title, _ = store.digests["aaaaaaaaaaa"]
    assert title == "aaaaaaaaaaa"
