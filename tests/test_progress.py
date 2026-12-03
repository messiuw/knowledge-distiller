import re
from pathlib import Path

from fakes import MANUAL_EN, FakeVideoSource, run

from knowledge_distiller.pipeline import Segment, VideoStatus

THREE_HOURS = 3 * 3600


def test_reports_download_transcription_and_summarization_for_a_whisper_video(
    tmp_path: Path,
) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={})
    progress: list[str] = []

    run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ", progress=progress)

    patterns = [
        r"\[dQw4w9WgXcQ\] Starting",
        r"\[dQw4w9WgXcQ\] Downloading audio",
        r"\[dQw4w9WgXcQ\] Transcribing audio",
        r"\[dQw4w9WgXcQ\] Transcribed in \d+s",
        r"\[dQw4w9WgXcQ\] Summarizing",
        r"\[dQw4w9WgXcQ\] Summarized in \d+s",
        r"\[dQw4w9WgXcQ\] Writing Digest",
    ]
    assert len(progress) == len(patterns)
    for message, pattern in zip(progress, patterns, strict=True):
        assert re.fullmatch(pattern, message), message


def test_reports_fetching_captions(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hi.")]})
    progress: list[str] = []

    run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ", progress=progress)

    assert "[dQw4w9WgXcQ] Fetching captions" in progress
    assert not any("Downloading audio" in message for message in progress)


def test_reports_use_of_cached_transcript(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hi.")]})
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "dQw4w9WgXcQ.captions.md").write_text("[00:00] Hi.\n", encoding="utf-8")
    progress: list[str] = []

    run(
        source,
        tmp_path / "transcripts",
        "https://youtu.be/dQw4w9WgXcQ",
        cache_dir=cache,
        progress=progress,
    )

    assert "[dQw4w9WgXcQ] Using cached Transcript" in progress
    assert not any("Fetching captions" in message for message in progress)


def test_skipped_video_reports_no_work_steps(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hi.")]})
    run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ")
    progress: list[str] = []

    [result] = run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ", progress=progress)

    assert result.status is VideoStatus.SKIPPED
    assert progress == []


def test_warns_about_video_longer_than_three_hours_and_still_processes_it(
    tmp_path: Path,
) -> None:
    source = FakeVideoSource()
    source.add(
        "dQw4w9WgXcQ",
        duration_seconds=THREE_HOURS + 1,
        tracks={MANUAL_EN: [Segment(0.0, "Hi.")]},
    )
    progress: list[str] = []

    [result] = run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ", progress=progress)

    assert result.status is VideoStatus.CREATED
    assert (
        "[dQw4w9WgXcQ] Warning: Video is 3:00:01 long; "
        "transcription and summarization may take a long time." in progress
    )


def test_video_of_exactly_three_hours_does_not_warn(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add(
        "dQw4w9WgXcQ",
        duration_seconds=THREE_HOURS,
        tracks={MANUAL_EN: [Segment(0.0, "Hi.")]},
    )
    progress: list[str] = []

    [result] = run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ", progress=progress)

    assert result.status is VideoStatus.CREATED
    assert not any("Warning" in message for message in progress)
