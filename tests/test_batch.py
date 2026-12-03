from pathlib import Path

from fakes import MANUAL_EN, FakeSummarizer, FakeVideoSource, run

from knowledge_distiller.cli import exit_code
from knowledge_distiller.pipeline import Segment, VideoResult, VideoStatus

GOOD = "https://youtu.be/dQw4w9WgXcQ"
GOOD_TOO = "https://youtu.be/aaaaaaaaaaa"
FAILING = "https://youtu.be/bbbbbbbbbbb"
SKIPPED = "https://youtu.be/ccccccccccc"
CRASHING = "https://youtu.be/ddddddddddd"


def _source() -> FakeVideoSource:
    source = FakeVideoSource()
    for video_id in ("dQw4w9WgXcQ", "aaaaaaaaaaa", "ccccccccccc", "ddddddddddd"):
        source.add(video_id, tracks={MANUAL_EN: [Segment(0.0, "Hi.")]})
    return source


def test_mixed_batch_reports_each_video_in_input_order_and_processes_all(tmp_path: Path) -> None:
    (tmp_path / "2026-01-15 Old [ccccccccccc].md").write_text("old")

    results = run(_source(), tmp_path, GOOD, "not a url", FAILING, SKIPPED, GOOD_TOO)

    assert [r.status for r in results] == [
        VideoStatus.CREATED,
        VideoStatus.FAILED,
        VideoStatus.FAILED,
        VideoStatus.SKIPPED,
        VideoStatus.CREATED,
    ]
    assert [r.url for r in results] == [GOOD, "not a url", FAILING, SKIPPED, GOOD_TOO]
    assert results[1].reason == "Not a YouTube Video URL"
    assert results[2].reason == "Video bbbbbbbbbbb is unavailable"


def test_unexpected_error_fails_only_that_video(tmp_path: Path) -> None:
    source = _source()
    source.crashing.add("ddddddddddd")

    results = run(source, tmp_path, CRASHING, GOOD)

    assert results[0].status is VideoStatus.FAILED
    assert results[0].reason == "Unexpected error: RuntimeError: adapter bug for ddddddddddd"
    assert results[1].status is VideoStatus.CREATED


def test_failed_video_does_not_stop_a_following_summarizer_failure_from_being_reported(
    tmp_path: Path,
) -> None:
    results = run(_source(), tmp_path, GOOD, GOOD_TOO, summarizer=FakeSummarizer(error="boom"))

    assert [r.status for r in results] == [VideoStatus.FAILED, VideoStatus.FAILED]


def _result(status: VideoStatus) -> VideoResult:
    return VideoResult("url", status)


def test_exit_code_is_non_zero_if_any_video_failed() -> None:
    results = [_result(VideoStatus.CREATED), _result(VideoStatus.FAILED)]

    assert exit_code(results) == 1


def test_exit_code_is_zero_for_created_and_skipped_videos() -> None:
    assert exit_code([_result(VideoStatus.CREATED), _result(VideoStatus.SKIPPED)]) == 0
    assert exit_code([_result(VideoStatus.SKIPPED)]) == 0
