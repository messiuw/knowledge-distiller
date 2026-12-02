from datetime import date
from pathlib import Path

import pytest
from fakes import FakeDigestStore, FakeSummarizer, FakeTranscriber, good_output

from knowledge_distiller.models import (
    CaptionTrack,
    ResultStatus,
    Segment,
    VideoMetadata,
)
from knowledge_distiller.pipeline import Adapters, Folders, Options, distill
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
        self.audio_dirs: list = []
        self.audio_error: str | None = None

    def add(
        self,
        video_id,
        *,
        title="A Title",
        language="en",
        captions=None,
        duration_seconds=600,
    ):
        """Add a Video; `captions` become its manual track in the original language."""
        self.metadata[video_id] = VideoMetadata(
            video_id, title, "A Channel", duration_seconds, language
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

    def download_audio(self, video_id, directory):
        self.audio_dirs.append(directory)
        if self.audio_error:
            raise VideoSourceError(self.audio_error)
        path = directory / f"{video_id}.m4a"
        path.write_bytes(b"dummy audio")
        return path


def run(
    source,
    urls,
    transcript_dir,
    summarizer=None,
    store=None,
    transcriber=None,
    options=None,
    cache_dir=None,
    **kwargs,
):
    return distill(
        urls,
        options or Options(),
        Adapters(
            video_source=source,
            summarizer=summarizer or FakeSummarizer(),
            digest_store=store or FakeDigestStore(),
            transcriber=transcriber or FakeTranscriber(),
        ),
        Folders(
            transcript_dir,
            cache_dir or transcript_dir.with_name(transcript_dir.name + "-cache"),
        ),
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


def test_video_without_suitable_captions_is_transcribed_with_whisper(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa")  # only auto-generated / translated captions exist
    transcriber = FakeTranscriber([Segment(0, "Spoken words.")], language="en")

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path, transcriber=transcriber)

    assert result.status is ResultStatus.CREATED
    assert len(transcriber.audio_files) == 1
    [file] = tmp_path.iterdir()
    text = file.read_text(encoding="utf-8")
    assert "- Source: Whisper\n" in text
    assert "[00:00] Spoken words." in text


def test_auto_generated_and_translated_captions_are_ignored(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", language="de")
    source.add_track("aaaaaaaaaaa", "de", [Segment(0, "auto")], manual=False)
    source.add_track("aaaaaaaaaaa", "de-orig", [Segment(0, "auto")], manual=False)
    source.add_track("aaaaaaaaaaa", "en", [Segment(0, "translated")], manual=False)
    source.add_track("aaaaaaaaaaa", "en", [Segment(0, "manual english")])
    transcriber = FakeTranscriber([Segment(0, "gesprochen.")], language="de")

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path, transcriber=transcriber)

    assert result.status is ResultStatus.CREATED
    [file] = tmp_path.iterdir()
    text = file.read_text(encoding="utf-8")
    assert "gesprochen." in text
    assert "auto" not in text and "translated" not in text
    assert "manual english" not in text


def test_manual_captions_are_preferred_over_whisper(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "From captions.")])
    transcriber = FakeTranscriber()

    run(source, [url("aaaaaaaaaaa")], tmp_path, transcriber=transcriber)

    [file] = tmp_path.iterdir()
    assert "- Source: captions\n" in file.read_text(encoding="utf-8")
    assert transcriber.audio_files == []
    assert source.audio_dirs == []


def test_transcribe_option_forces_whisper_even_with_manual_captions(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "From captions.")])
    transcriber = FakeTranscriber([Segment(0, "From whisper.")])

    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        tmp_path,
        transcriber=transcriber,
        options=Options(transcribe=True),
    )

    assert result.status is ResultStatus.CREATED
    text = next(tmp_path.iterdir()).read_text(encoding="utf-8")
    assert "From whisper." in text
    assert "From captions." not in text


def test_header_states_whisper_and_the_detected_language(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", language="en")
    transcriber = FakeTranscriber(language="fr")

    run(source, [url("aaaaaaaaaaa")], tmp_path, transcriber=transcriber)

    text = next(tmp_path.iterdir()).read_text(encoding="utf-8")
    assert "- Language: fr\n- Source: Whisper\n" in text


def test_summarizer_receives_the_whisper_segments(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa")
    segments = [Segment(3, "Whisper words.")]
    summarizer = FakeSummarizer()

    run(
        source,
        [url("aaaaaaaaaaa")],
        tmp_path,
        summarizer=summarizer,
        transcriber=FakeTranscriber(segments),
    )

    assert summarizer.calls[0][1] == segments


def test_audio_directory_is_removed_after_transcription(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa")
    transcriber = FakeTranscriber()

    run(source, [url("aaaaaaaaaaa")], tmp_path, transcriber=transcriber)

    assert transcriber.existed == [True]
    [audio_dir] = source.audio_dirs
    assert not audio_dir.exists()


def test_audio_directory_is_removed_when_the_transcriber_fails(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa")
    transcriber = FakeTranscriber(error="whisper-cli crashed")
    store = FakeDigestStore()

    [result] = run(
        source, [url("aaaaaaaaaaa")], tmp_path, store=store, transcriber=transcriber
    )

    assert result.status is ResultStatus.FAILED
    assert "transcription failed: whisper-cli crashed" in result.message
    [audio_dir] = source.audio_dirs
    assert not audio_dir.exists()
    assert list(tmp_path.iterdir()) == []
    assert store.notes == []


def test_audio_download_failure_fails_and_removes_the_audio_directory(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa")
    source.audio_error = "could not download audio: blocked"
    transcriber = FakeTranscriber()

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path, transcriber=transcriber)

    assert result.status is ResultStatus.FAILED
    assert result.message == "could not download audio: blocked"
    assert transcriber.audio_files == []
    assert not source.audio_dirs[0].exists()
    assert list(tmp_path.iterdir()) == []


def test_whisper_finding_no_speech_fails_and_writes_nothing(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa")

    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        tmp_path,
        transcriber=FakeTranscriber(segments=[]),
    )

    assert result.status is ResultStatus.FAILED
    assert "no speech" in result.message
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


def test_unknown_original_language_uses_whisper_even_with_captions(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", language=None, captions=[Segment(0, "x")])
    transcriber = FakeTranscriber(language="es")

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path, transcriber=transcriber)

    assert result.status is ResultStatus.CREATED
    text = next(tmp_path.iterdir()).read_text(encoding="utf-8")
    assert "- Language: es\n- Source: Whisper\n" in text


def test_manual_track_without_text_falls_back_to_whisper(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[])
    transcriber = FakeTranscriber()

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path, transcriber=transcriber)

    assert result.status is ResultStatus.CREATED
    assert len(transcriber.audio_files) == 1


def progress_steps(source, tmp_path, **kwargs):
    steps = []
    run(
        source,
        [url("aaaaaaaaaaa")],
        tmp_path,
        on_progress=lambda u, step: steps.append(step),
        **kwargs,
    )
    return steps


def test_unreadable_manual_track_falls_back_to_whisper_and_says_why(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "x")])
    source.broken_tracks.add(CaptionTrack("en", True))
    transcriber = FakeTranscriber()

    steps = progress_steps(source, tmp_path, transcriber=transcriber)

    assert len(transcriber.audio_files) == 1
    assert (
        "manual captions (en) unreadable: caption track has no json3 format;"
        " transcribing with Whisper" in steps
    )


def test_progress_says_why_whisper_was_chosen(tmp_path):
    cases = {
        "no manual captions in the original language (en); transcribing with Whisper": (
            {"captions": None},
            Options(),
        ),
        "--transcribe given; transcribing with Whisper": (
            {"captions": [Segment(0, "x")]},
            Options(transcribe=True),
        ),
        "original language unknown; transcribing with Whisper": (
            {"language": None, "captions": [Segment(0, "x")]},
            Options(),
        ),
        "manual captions (en) contain no text; transcribing with Whisper": (
            {"captions": []},
            Options(),
        ),
    }
    for number, (expected, (video, options)) in enumerate(cases.items()):
        source = FakeVideoSource()
        source.add("aaaaaaaaaaa", **video)

        steps = progress_steps(source, tmp_path / str(number), options=options)

        assert expected in steps


def test_captions_are_used_without_a_whisper_reason(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "x")])

    steps = progress_steps(source, tmp_path)

    assert not any("Whisper" in step for step in steps)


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


class ForbiddenVideoSource:
    """Fails the test on any use."""

    def __getattr__(self, name):
        raise AssertionError(f"VideoSource.{name} must not be used")


def snapshot(directory):
    return {p.name: p.read_text(encoding="utf-8") for p in directory.iterdir()}


def distill_once(tmp_path, video_id="aaaaaaaaaaa", **kwargs):
    """Distill a Video once and return the store holding its Digest."""
    source = FakeVideoSource()
    source.add(video_id, captions=[Segment(0, "Old text.")], **kwargs)
    store = FakeDigestStore()
    run(source, [url(video_id)], tmp_path, store=store)
    return store


def test_distilled_video_is_skipped_without_touching_any_adapter(tmp_path):
    store = distill_once(tmp_path)
    before = snapshot(tmp_path)
    notes_before = list(store.notes)
    summarizer, transcriber = FakeSummarizer(), FakeTranscriber()

    [result] = distill(
        [url("aaaaaaaaaaa")],
        Options(),
        Adapters(ForbiddenVideoSource(), summarizer, store, transcriber),
        Folders(tmp_path, tmp_path.with_name(tmp_path.name + "-cache")),
        today=TODAY,
    )

    assert result.status is ResultStatus.SKIPPED
    assert result.video_id == "aaaaaaaaaaa"
    assert "2026-12-02 A Title [aaaaaaaaaaa].md" in result.message
    assert summarizer.calls == [] and transcriber.audio_files == []
    assert store.notes == notes_before
    assert snapshot(tmp_path) == before


def test_skip_works_for_every_url_form(tmp_path):
    distill_once(tmp_path)

    results = distill(
        [
            "https://youtu.be/aaaaaaaaaaa?t=5",
            "https://www.youtube.com/shorts/aaaaaaaaaaa",
        ],
        Options(),
        Adapters(
            ForbiddenVideoSource(),
            FakeSummarizer(),
            FakeDigestStore(),
            FakeTranscriber(),
        ),
        Folders(tmp_path, tmp_path.with_name(tmp_path.name + "-cache")),
        today=TODAY,
    )

    assert [r.status for r in results] == [ResultStatus.SKIPPED] * 2


def test_video_id_match_is_case_sensitive_and_ignores_partial_files(tmp_path):
    (tmp_path / "2026-01-01 X [AAAAAAAAAAA].md").write_text("other video")
    (tmp_path / "2026-01-01 X [aaaaaaaaaaa].md.tmp").write_text("partial")
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "Text.")])

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path)

    assert result.status is ResultStatus.CREATED


def test_force_replaces_digest_and_transcript(tmp_path):
    store = distill_once(tmp_path)
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "New text.")])

    [result] = run(
        source, [url("aaaaaaaaaaa")], tmp_path, store=store, options=Options(force=True)
    )

    assert result.status is ResultStatus.CREATED
    assert len(store.notes) == 1
    [file] = tmp_path.iterdir()
    assert "New text." in file.read_text(encoding="utf-8")
    assert "Old text." not in file.read_text(encoding="utf-8")


def test_force_with_changed_title_removes_the_old_transcript_file(tmp_path):
    store = distill_once(tmp_path, title="Old Title")
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", title="New Title", captions=[Segment(0, "New text.")])

    run(
        source, [url("aaaaaaaaaaa")], tmp_path, store=store, options=Options(force=True)
    )

    [file] = tmp_path.iterdir()
    assert file.name == "2026-12-02 New Title [aaaaaaaaaaa].md"
    assert len(store.notes) == 1


def test_force_keeps_other_videos_files(tmp_path):
    distill_once(tmp_path, video_id="bbbbbbbbbbb")
    store = distill_once(tmp_path)
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", title="New", captions=[Segment(0, "x")])

    run(
        source, [url("aaaaaaaaaaa")], tmp_path, store=store, options=Options(force=True)
    )

    assert sorted(snapshot(tmp_path)) == [
        "2026-12-02 A Title [bbbbbbbbbbb].md",
        "2026-12-02 New [aaaaaaaaaaa].md",
    ]


def test_force_where_summarizer_fails_keeps_old_transcript_and_digest(tmp_path):
    store = distill_once(tmp_path)
    before, notes_before = snapshot(tmp_path), list(store.notes)
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", title="New Title", captions=[Segment(0, "New text.")])

    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        tmp_path,
        summarizer=FakeSummarizer(error="boom"),
        store=store,
        options=Options(force=True),
    )

    assert result.status is ResultStatus.FAILED
    assert snapshot(tmp_path) == before
    assert store.notes == notes_before


def test_same_video_twice_in_a_batch_is_skipped_the_second_time(tmp_path):
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "Text.")])
    store = FakeDigestStore()

    results = run(
        source,
        [url("aaaaaaaaaaa"), "https://youtu.be/aaaaaaaaaaa"],
        tmp_path,
        store=store,
    )

    assert [r.status for r in results] == [ResultStatus.CREATED, ResultStatus.SKIPPED]
    assert len(store.notes) == 1


def test_same_video_twice_in_a_batch_with_force_is_regenerated_only_once(tmp_path):
    store = distill_once(tmp_path)
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "New text.")])
    summarizer = FakeSummarizer()

    results = run(
        source,
        [url("aaaaaaaaaaa"), "https://youtu.be/aaaaaaaaaaa"],
        tmp_path,
        summarizer=summarizer,
        store=store,
        options=Options(force=True),
    )

    assert [r.status for r in results] == [ResultStatus.CREATED, ResultStatus.SKIPPED]
    assert len(summarizer.calls) == 1
    assert len(store.notes) == 1


def test_force_with_case_only_title_change_keeps_the_new_transcript(tmp_path):
    # On a case-insensitive file system (APFS, iCloud Drive) both names are the
    # same file. Here (case-sensitive) both files exist; what is asserted is
    # that the freshly written Transcript is never deleted, i.e. the case-only
    # difference is not treated as an "old" file to remove.
    store = distill_once(tmp_path, title="hello world")
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", title="Hello World", captions=[Segment(0, "New text.")])

    [result] = run(
        source, [url("aaaaaaaaaaa")], tmp_path, store=store, options=Options(force=True)
    )

    assert result.status is ResultStatus.CREATED
    new = tmp_path / "2026-12-02 Hello World [aaaaaaaaaaa].md"
    assert "New text." in new.read_text(encoding="utf-8")


def test_unreadable_transcript_folder_fails_the_video_not_the_batch(
    tmp_path, monkeypatch
):
    source, store = digest_for()

    def deny(self):
        raise PermissionError("Operation not permitted")

    monkeypatch.setattr(Path, "iterdir", deny)

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path, store=store)

    assert result.status is ResultStatus.FAILED
    assert "could not read Transcript folder" in result.message
    assert "Operation not permitted" in result.message
    assert store.notes == []


def test_icloud_placeholder_counts_as_distilled(tmp_path):
    (tmp_path / ".2026-12-01 Title [aaaaaaaaaaa].md.icloud").write_text("stub")

    [result] = distill(
        [url("aaaaaaaaaaa")],
        Options(),
        Adapters(
            ForbiddenVideoSource(),
            FakeSummarizer(),
            FakeDigestStore(),
            FakeTranscriber(),
        ),
        Folders(tmp_path, tmp_path.with_name(tmp_path.name + "-cache")),
        today=TODAY,
    )

    assert result.status is ResultStatus.SKIPPED


def test_force_removes_icloud_placeholders_of_the_video(tmp_path):
    placeholder = tmp_path / ".2026-12-01 Title [aaaaaaaaaaa].md.icloud"
    placeholder.write_text("stub")
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "New text.")])

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path, options=Options(force=True))

    assert result.status is ResultStatus.CREATED
    assert [f.name for f in tmp_path.iterdir()] == [
        "2026-12-02 A Title [aaaaaaaaaaa].md"
    ]


def test_force_where_digest_store_fails_keeps_old_transcript_and_digest(tmp_path):
    store = distill_once(tmp_path)
    before, notes_before = snapshot(tmp_path), list(store.notes)
    store.error = "Notes is not reachable"
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", title="New Title", captions=[Segment(0, "New text.")])

    [result] = run(
        source, [url("aaaaaaaaaaa")], tmp_path, store=store, options=Options(force=True)
    )

    assert result.status is ResultStatus.FAILED
    assert "Notes is not reachable" in result.message
    assert snapshot(tmp_path) == before
    assert store.notes == notes_before


def test_force_where_transcript_write_fails_says_to_rerun_with_force(tmp_path):
    distill_once(tmp_path, title="Old Title")
    old = "2026-12-02 Old Title [aaaaaaaaaaa].md"
    (tmp_path / "2026-12-02 New Title [aaaaaaaaaaa].md").mkdir()
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", title="New Title", captions=[Segment(0, "New text.")])

    [result] = run(source, [url("aaaaaaaaaaa")], tmp_path, options=Options(force=True))

    assert result.status is ResultStatus.FAILED
    assert "could not write Transcript" in result.message
    assert "with --force" in result.message
    assert (tmp_path / old).is_file()


def test_old_transcript_removal_failure_is_a_warning_and_tries_all_files(
    tmp_path, monkeypatch
):
    stuck = tmp_path / "2026-11-01 Stuck [aaaaaaaaaaa].md"
    removable = tmp_path / "2026-11-02 Removable [aaaaaaaaaaa].md"
    stuck.write_text("old")
    removable.write_text("old")
    original_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self == stuck:
            raise PermissionError("locked")
        original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "New text.")])
    summarizer = FakeSummarizer()

    results = run(
        source,
        [url("aaaaaaaaaaa"), "https://youtu.be/aaaaaaaaaaa"],
        tmp_path,
        summarizer=summarizer,
        options=Options(force=True),
    )

    assert results[0].status is ResultStatus.CREATED
    assert "warning" in results[0].message
    assert stuck.name in results[0].message
    assert removable.name not in results[0].message
    assert not removable.exists()
    assert (tmp_path / "2026-12-02 A Title [aaaaaaaaaaa].md").is_file()
    # The repeated URL in the batch is not redone.
    assert results[1].status is ResultStatus.SKIPPED
    assert len(summarizer.calls) == 1


# --- mixed batches ---------------------------------------------------------


def test_mixed_batch_gives_one_correct_result_per_url_in_order(tmp_path):
    source = FakeVideoSource()
    for video_id in ("aaaaaaaaaaa", "ccccccccccc", "ddddddddddd"):
        source.add(video_id, captions=[Segment(0, "Hi.")])
    source.broken.add("ddddddddddd")
    store = FakeDigestStore()
    run(source, [url("aaaaaaaaaaa")], tmp_path, store=store)  # already distilled

    urls = [
        url("ccccccccccc"),
        "https://example.com/not-youtube",
        url("aaaaaaaaaaa"),
        url("ddddddddddd"),
    ]
    reported = []
    results = run(source, urls, tmp_path, store=store, on_result=reported.append)

    assert [r.url for r in results] == urls
    assert [r.status for r in results] == [
        ResultStatus.CREATED,
        ResultStatus.FAILED,
        ResultStatus.SKIPPED,
        ResultStatus.FAILED,
    ]
    assert results[1].video_id is None
    assert results[3].video_id == "ddddddddddd"
    assert "video unavailable" in results[3].message
    assert reported == results
    assert set(store.digests) == {"aaaaaaaaaaa", "ccccccccccc"}
    assert len(list(tmp_path.iterdir())) == 2


# --- Transcript cache ------------------------------------------------------


def cache_files(cache_dir):
    return sorted(cache_dir.iterdir()) if cache_dir.is_dir() else []


class CountingVideoSource(FakeVideoSource):
    def __init__(self):
        super().__init__()
        self.caption_calls = 0
        self.track_calls = 0

    def list_caption_tracks(self, video_id):
        self.track_calls += 1
        return super().list_caption_tracks(video_id)

    def get_caption_segments(self, video_id, track):
        self.caption_calls += 1
        return super().get_caption_segments(video_id, track)


def whisper_source():
    source = CountingVideoSource()
    source.add("aaaaaaaaaaa", title="Cached")  # no captions: Whisper is needed
    return source


def test_failed_summarizer_writes_nothing_and_keeps_the_cache(tmp_path):
    source, store = digest_for()
    cache = tmp_path / "cache"

    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        tmp_path / "transcripts",
        FakeSummarizer(error="boom"),
        store,
        cache_dir=cache,
    )

    assert result.status is ResultStatus.FAILED
    assert store.notes == []
    assert not (tmp_path / "transcripts").exists() or not list(
        (tmp_path / "transcripts").iterdir()
    )
    assert [f.name for f in cache_files(cache)] == ["aaaaaaaaaaa.json"]


def test_failed_digest_store_writes_nothing_and_keeps_the_cache(tmp_path):
    source, _ = digest_for()
    store = FakeDigestStore(error="Notes down")
    cache = tmp_path / "cache"

    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        tmp_path / "transcripts",
        store=store,
        cache_dir=cache,
    )

    assert result.status is ResultStatus.FAILED
    assert store.notes == []
    assert list((tmp_path / "transcripts").iterdir()) == []
    assert [f.name for f in cache_files(cache)] == ["aaaaaaaaaaa.json"]


def test_retry_uses_cached_whisper_transcript_without_transcribing(tmp_path):
    source = whisper_source()
    transcriber = FakeTranscriber(
        [Segment(0, "First."), Segment(7.5, "Second.")], language="de"
    )
    transcripts, cache = tmp_path / "transcripts", tmp_path / "cache"
    [first] = run(
        source,
        [url("aaaaaaaaaaa")],
        transcripts,
        FakeSummarizer(error="boom"),
        transcriber=transcriber,
        cache_dir=cache,
    )
    assert first.status is ResultStatus.FAILED
    assert len(source.audio_dirs) == 1
    calls = (source.track_calls, source.caption_calls)

    progress = []
    summarizer = FakeSummarizer()
    [second] = run(
        source,
        [url("aaaaaaaaaaa")],
        transcripts,
        summarizer,
        transcriber=transcriber,
        cache_dir=cache,
        on_progress=lambda u, step: progress.append(step),
    )

    assert second.status is ResultStatus.CREATED
    assert len(transcriber.audio_files) == 1  # not transcribed again
    assert len(source.audio_dirs) == 1  # no second download
    assert (source.track_calls, source.caption_calls) == calls
    assert any("using cached Transcript" in step for step in progress)
    assert summarizer.calls[0][1] == [Segment(0, "First."), Segment(7.5, "Second.")]
    [file] = transcripts.iterdir()
    text = file.read_text(encoding="utf-8")
    assert "- Language: de" in text and "- Source: Whisper" in text
    assert "First. Second." in text


def test_retry_uses_cached_captions_without_fetching_them_again(tmp_path):
    source = CountingVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "Cap.")])
    transcripts, cache = tmp_path / "transcripts", tmp_path / "cache"
    run(
        source,
        [url("aaaaaaaaaaa")],
        transcripts,
        FakeSummarizer(error="boom"),
        cache_dir=cache,
    )
    calls = (source.track_calls, source.caption_calls)

    [result] = run(source, [url("aaaaaaaaaaa")], transcripts, cache_dir=cache)

    assert result.status is ResultStatus.CREATED
    assert (source.track_calls, source.caption_calls) == calls
    assert "- Source: captions" in next(transcripts.iterdir()).read_text("utf-8")


def test_cache_entry_is_removed_after_full_success(tmp_path):
    source, _ = digest_for()
    cache = tmp_path / "cache"

    [result] = run(
        source, [url("aaaaaaaaaaa")], tmp_path / "transcripts", cache_dir=cache
    )

    assert result.status is ResultStatus.CREATED
    assert cache_files(cache) == []


def test_cache_is_kept_when_the_transcript_file_cannot_be_written(tmp_path):
    source, _ = digest_for()
    blocker = tmp_path / "transcripts"
    blocker.write_text("a file, not a folder")
    cache = tmp_path / "cache"

    [result] = run(source, [url("aaaaaaaaaaa")], blocker, cache_dir=cache)

    assert result.status is ResultStatus.FAILED
    assert [f.name for f in cache_files(cache)] == ["aaaaaaaaaaa.json"]


def seed_failed_run(source, transcripts, cache, options=None, transcriber=None):
    run(
        source,
        [url("aaaaaaaaaaa")],
        transcripts,
        FakeSummarizer(error="boom"),
        transcriber=transcriber,
        options=options,
        cache_dir=cache,
    )


def test_transcribe_ignores_a_cached_captions_transcript(tmp_path):
    source = CountingVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "Cap.")])
    transcripts, cache = tmp_path / "transcripts", tmp_path / "cache"
    seed_failed_run(source, transcripts, cache)
    transcriber = FakeTranscriber([Segment(0, "Whisper says.")])

    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        transcripts,
        transcriber=transcriber,
        options=Options(transcribe=True),
        cache_dir=cache,
    )

    assert result.status is ResultStatus.CREATED
    assert len(transcriber.audio_files) == 1
    assert "- Source: Whisper" in next(transcripts.iterdir()).read_text("utf-8")


def test_transcribe_may_reuse_a_cached_whisper_transcript(tmp_path):
    source = whisper_source()
    transcripts, cache = tmp_path / "transcripts", tmp_path / "cache"
    transcriber = FakeTranscriber()
    seed_failed_run(source, transcripts, cache, transcriber=transcriber)

    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        transcripts,
        transcriber=transcriber,
        options=Options(transcribe=True),
        cache_dir=cache,
    )

    assert result.status is ResultStatus.CREATED
    assert len(transcriber.audio_files) == 1


def test_force_alone_may_reuse_the_cache(tmp_path):
    source = whisper_source()
    transcripts, cache = tmp_path / "transcripts", tmp_path / "cache"
    transcriber = FakeTranscriber()
    seed_failed_run(source, transcripts, cache, transcriber=transcriber)

    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        transcripts,
        transcriber=transcriber,
        options=Options(force=True),
        cache_dir=cache,
    )

    assert result.status is ResultStatus.CREATED
    assert len(transcriber.audio_files) == 1


def cache_entry(
    video_id="aaaaaaaaaaa",
    source="WHISPER",
    model='"m"',
    segments='[{"start_seconds": 0, "text": "x"}]',
    version=2,
):
    return (
        f'{{"version": {version}, "video_id": "{video_id}", "language": "en", '
        f'"source": "{source}", "whisper_model": {model}, "segments": {segments}}}'
    ).encode()


@pytest.mark.parametrize(
    "content",
    [
        b"not json at all",
        b"\xff\xfe binary",
        b"{}",
        cache_entry(segments="[]"),
        cache_entry(video_id="bbbbbbbbbbb"),
        cache_entry(source="NOPE"),
        cache_entry(segments='[{"start_seconds": "0", "text": 1}]'),
        cache_entry(version=1),
        cache_entry(model="null"),
        cache_entry(source="CAPTIONS"),
        cache_entry(segments='[{"start_seconds": NaN, "text": "x"}]'),
        cache_entry(segments='[{"start_seconds": Infinity, "text": "x"}]'),
        cache_entry(segments='[{"start_seconds": -1, "text": "x"}]'),
    ],
)
def test_corrupt_cache_entry_is_ignored_and_the_video_processed_normally(
    tmp_path, content
):
    source = whisper_source()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "aaaaaaaaaaa.json").write_bytes(content)
    transcriber = FakeTranscriber([Segment(0, "Fresh.")])
    progress = []

    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        tmp_path / "transcripts",
        transcriber=transcriber,
        cache_dir=cache,
        on_notice=lambda u, text: progress.append(text),
    )

    assert result.status is ResultStatus.CREATED
    assert len(transcriber.audio_files) == 1
    assert any("ignoring unusable cached Transcript" in text for text in progress)
    assert cache_files(cache) == []


def test_unreadable_cache_entry_does_not_crash_the_batch(tmp_path):
    source = whisper_source()
    cache = tmp_path / "cache"
    (cache / "aaaaaaaaaaa.json").mkdir(parents=True)  # a directory, not a file

    [result] = run(
        source, [url("aaaaaaaaaaa")], tmp_path / "transcripts", cache_dir=cache
    )

    assert result.status is ResultStatus.CREATED


def test_skipped_video_keeps_its_cache_entry_and_mentions_it(tmp_path):
    source = whisper_source()
    transcripts, cache = tmp_path / "transcripts", tmp_path / "cache"
    run(source, [url("aaaaaaaaaaa")], transcripts, cache_dir=cache)
    cache.mkdir(exist_ok=True)
    (cache / "aaaaaaaaaaa.json").write_text("newer than the Transcript file")

    [result] = run(source, [url("aaaaaaaaaaa")], transcripts, cache_dir=cache)

    assert result.status is ResultStatus.SKIPPED
    assert "cached Transcript exists and will be used with --force" in result.message
    assert [f.name for f in cache_files(cache)] == ["aaaaaaaaaaa.json"]


def test_skip_message_does_not_mention_a_cache_when_there_is_none(tmp_path):
    source = whisper_source()
    transcripts, cache = tmp_path / "transcripts", tmp_path / "cache"
    run(source, [url("aaaaaaaaaaa")], transcripts, cache_dir=cache)

    [result] = run(source, [url("aaaaaaaaaaa")], transcripts, cache_dir=cache)

    assert result.status is ResultStatus.SKIPPED
    assert "cached" not in result.message


def test_failed_cache_write_is_reported_in_created_and_failed_results(tmp_path):
    blocked_cache = tmp_path / "cache"
    blocked_cache.write_text("a file, not a folder")
    source, _ = digest_for()

    [created] = run(
        source, [url("aaaaaaaaaaa")], tmp_path / "t1", cache_dir=blocked_cache
    )
    [failed] = run(
        source,
        [url("aaaaaaaaaaa")],
        tmp_path / "t2",
        FakeSummarizer(error="boom"),
        cache_dir=blocked_cache,
    )

    assert created.status is ResultStatus.CREATED
    assert "(warning: could not cache Transcript:" in created.message
    assert failed.status is ResultStatus.FAILED
    assert failed.message.startswith("summarizing failed: boom")
    assert "(warning: could not cache Transcript:" in failed.message


def test_transcript_write_failure_after_the_digest_keeps_cache_and_retry_reuses_it(
    tmp_path,
):
    source = CountingVideoSource()
    source.add("aaaaaaaaaaa", title="Plain Title")  # Whisper is needed
    transcripts, cache = tmp_path / "transcripts", tmp_path / "cache"
    transcriber = FakeTranscriber()
    store = FakeDigestStore()
    transcripts.mkdir()
    # Passes the writability pre-check but cannot be replaced by the file.
    blocker = transcripts / "2026-12-02 Plain Title [aaaaaaaaaaa].md"
    blocker.mkdir()

    [first] = run(
        source,
        [url("aaaaaaaaaaa")],
        transcripts,
        store=store,
        transcriber=transcriber,
        cache_dir=cache,
    )

    assert first.status is ResultStatus.FAILED
    assert "could not write Transcript" in first.message
    assert len(store.notes) == 1  # the Digest was written before the failure
    assert [f.name for f in cache_files(cache)] == ["aaaaaaaaaaa.json"]

    blocker.rmdir()
    [second] = run(
        source,
        [url("aaaaaaaaaaa")],
        transcripts,
        store=store,
        transcriber=transcriber,
        cache_dir=cache,
    )

    assert second.status is ResultStatus.CREATED
    assert len(transcriber.audio_files) == 1  # not transcribed again
    assert len(store.notes) == 1  # replaced, not duplicated
    assert [f.name for f in transcripts.iterdir()] == [blocker.name]
    assert cache_files(cache) == []


def test_transcribe_ignores_a_cached_whisper_transcript_of_another_model(tmp_path):
    source = whisper_source()
    transcripts, cache = tmp_path / "transcripts", tmp_path / "cache"
    seed_failed_run(
        source, transcripts, cache, transcriber=FakeTranscriber(model="small")
    )
    transcriber = FakeTranscriber([Segment(0, "Big.")], model="large")

    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        transcripts,
        transcriber=transcriber,
        options=Options(transcribe=True),
        cache_dir=cache,
    )

    assert result.status is ResultStatus.CREATED
    assert len(transcriber.audio_files) == 1
    assert "Big." in next(transcripts.iterdir()).read_text("utf-8")


def test_old_format_cache_entry_is_ignored(tmp_path):
    source = whisper_source()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "aaaaaaaaaaa.json").write_text(
        '{"version": 1, "video_id": "aaaaaaaaaaa", "language": "en",'
        ' "source": "WHISPER", "segments": [{"start_seconds": 0, "text": "x"}]}'
    )
    transcriber = FakeTranscriber()

    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        tmp_path / "transcripts",
        transcriber=transcriber,
        cache_dir=cache,
    )

    assert result.status is ResultStatus.CREATED
    assert len(transcriber.audio_files) == 1


# --- Unexpected errors -----------------------------------------------------


class ExplodingVideoSource(FakeVideoSource):
    def get_metadata(self, video_id):
        if video_id == "bbbbbbbbbbb":
            raise RuntimeError("kaboom")
        return super().get_metadata(video_id)


def test_unexpected_error_fails_that_video_and_the_batch_goes_on(tmp_path):
    source = ExplodingVideoSource()
    source.add("aaaaaaaaaaa", captions=[Segment(0, "A.")])
    source.add("bbbbbbbbbbb", captions=[Segment(0, "B.")])
    source.add("ccccccccccc", captions=[Segment(0, "C.")])

    results = run(
        source,
        [url("aaaaaaaaaaa"), url("bbbbbbbbbbb"), url("ccccccccccc")],
        tmp_path,
    )

    assert [r.status for r in results] == [
        ResultStatus.CREATED,
        ResultStatus.FAILED,
        ResultStatus.CREATED,
    ]
    assert results[1].video_id == "bbbbbbbbbbb"
    assert results[1].message == "unexpected error: RuntimeError('kaboom')"


def test_failure_to_create_the_audio_folder_fails_the_video_not_the_batch(
    tmp_path, monkeypatch
):
    def no_space(prefix):
        raise OSError("no space left")

    monkeypatch.setattr("knowledge_distiller.pipeline.tempfile.mkdtemp", no_space)
    source = FakeVideoSource()
    source.add("aaaaaaaaaaa")  # needs Whisper
    source.add("bbbbbbbbbbb", captions=[Segment(0, "B.")])

    results = run(source, [url("aaaaaaaaaaa"), url("bbbbbbbbbbb")], tmp_path)

    assert [r.status for r in results] == [ResultStatus.FAILED, ResultStatus.CREATED]
    assert "no space left" in results[0].message


def long_video_run(tmp_path, duration_seconds):
    source = FakeVideoSource()
    source.add(
        "aaaaaaaaaaa",
        captions=[Segment(0, "Hello.")],
        duration_seconds=duration_seconds,
    )
    notices = []
    [result] = run(
        source,
        [url("aaaaaaaaaaa")],
        tmp_path,
        on_notice=lambda u, text: notices.append(text),
    )
    return result, notices


def test_video_longer_than_three_hours_warns_but_is_still_processed(tmp_path):
    result, notices = long_video_run(tmp_path, 3 * 3600 + 1)
    text = (
        "Video is 3:00:01 long (over 3 hours); "
        "processing without chunking may take a long time"
    )

    assert result.status is ResultStatus.CREATED
    assert f"(warning: {text})" in result.message
    assert notices == [f"warning: {text}"]
    assert len(list(tmp_path.iterdir())) == 1


@pytest.mark.parametrize("duration", [3 * 3600, 600])
def test_video_of_three_hours_or_less_has_no_warning(tmp_path, duration):
    result, notices = long_video_run(tmp_path, duration)

    assert result.status is ResultStatus.CREATED
    assert "warning" not in result.message
    assert notices == []
