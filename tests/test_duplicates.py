from pathlib import Path

import pytest
from fakes import (
    MANUAL_EN,
    FakeDigestStore,
    FakeSummarizer,
    FakeTranscriber,
    FakeVideoSource,
    cache_dir_for,
    run,
)

from knowledge_distiller.pipeline import Digest, Segment, VideoStatus

OLD_FILE_NAME = "2026-01-15 Old Title [dQw4w9WgXcQ].md"
NEW_FILE_NAME = "2026-12-02 Some Title [dQw4w9WgXcQ].md"


def _source() -> FakeVideoSource:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hello.")]})
    return source


def _existing_transcript(directory: Path, name: str = OLD_FILE_NAME) -> Path:
    path = directory / name
    path.write_text("old transcript")
    return path


def test_already_distilled_video_is_skipped_without_fetching_or_writing(tmp_path: Path) -> None:
    existing = _existing_transcript(tmp_path)
    source = _source()
    transcriber = FakeTranscriber()
    summarizer = FakeSummarizer()
    store = FakeDigestStore()

    [result] = run(
        source,
        tmp_path,
        "https://youtu.be/dQw4w9WgXcQ",
        transcriber=transcriber,
        summarizer=summarizer,
        digest_store=store,
    )

    assert result.status is VideoStatus.SKIPPED
    assert result.video_id == "dQw4w9WgXcQ"
    assert result.reason == f"Already distilled: {OLD_FILE_NAME}"
    assert source.fetched_captions == []
    assert source.downloaded_audio == []
    assert transcriber.audio_existed == []
    assert summarizer.transcripts == []
    assert store.digests == []
    assert [p.name for p in tmp_path.iterdir()] == [OLD_FILE_NAME]
    assert existing.read_text() == "old transcript"


def test_video_is_not_fetched_at_all_when_skipped(tmp_path: Path) -> None:
    _existing_transcript(tmp_path)

    # The source knows no Video: fetching metadata would make the result FAILED.
    [result] = run(FakeVideoSource(), tmp_path, "https://youtu.be/dQw4w9WgXcQ")

    assert result.status is VideoStatus.SKIPPED


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ?si=abcdef",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
    ],
)
def test_skips_regardless_of_the_url_form_used_to_submit_the_video(
    tmp_path: Path, url: str
) -> None:
    _existing_transcript(tmp_path)

    [result] = run(_source(), tmp_path, url)

    assert result.status is VideoStatus.SKIPPED


def test_other_videos_transcript_files_do_not_cause_a_skip(tmp_path: Path) -> None:
    _existing_transcript(tmp_path, "2026-01-15 Old Title [AAAAAAAAAAA].md")

    [result] = run(_source(), tmp_path, "https://youtu.be/dQw4w9WgXcQ")

    assert result.status is VideoStatus.CREATED


def test_force_replaces_digest_and_transcript_file(tmp_path: Path) -> None:
    old = _existing_transcript(tmp_path)
    store = FakeDigestStore(digests=[Digest("dQw4w9WgXcQ", "Old Title", "<p>old</p>")])

    [result] = run(
        _source(), tmp_path, "https://youtu.be/dQw4w9WgXcQ", digest_store=store, force=True
    )

    assert result.status is VideoStatus.CREATED
    assert result.transcript_file == tmp_path / NEW_FILE_NAME
    assert store.replaced == ["dQw4w9WgXcQ"]
    assert store.created == []
    [digest] = store.digests
    assert digest.title == "Some Title"
    assert [p.name for p in tmp_path.iterdir()] == [NEW_FILE_NAME]
    assert not old.exists()


def test_force_removes_all_old_transcript_files_of_the_video(tmp_path: Path) -> None:
    _existing_transcript(tmp_path, OLD_FILE_NAME)
    _existing_transcript(tmp_path, "2026-03-01 Another Title [dQw4w9WgXcQ].md")
    other = _existing_transcript(tmp_path, "2026-01-15 Old Title [AAAAAAAAAAA].md")

    run(_source(), tmp_path, "https://youtu.be/dQw4w9WgXcQ", force=True)

    assert sorted(p.name for p in tmp_path.iterdir()) == [other.name, NEW_FILE_NAME]


def test_force_warns_about_old_files_that_cannot_be_removed_and_removes_the_others(
    tmp_path: Path,
) -> None:
    # A non-empty directory cannot be unlinked, on macOS and Linux alike.
    stuck = tmp_path / "2026-01-01 Stuck [dQw4w9WgXcQ].md"
    stuck.mkdir()
    (stuck / "content").write_text("x")
    removable = _existing_transcript(tmp_path, "2026-02-01 Removable [dQw4w9WgXcQ].md")
    store = FakeDigestStore()

    [result] = run(
        _source(), tmp_path, "https://youtu.be/dQw4w9WgXcQ", digest_store=store, force=True
    )

    assert result.status is VideoStatus.CREATED
    assert result.reason is None
    assert result.warning is not None
    assert result.warning.startswith(
        "Digest and Transcript file written, but cleanup failed: "
        "Could not remove old Transcript file 2026-01-01 Stuck"
    )
    assert store.replaced == ["dQw4w9WgXcQ"]
    assert (tmp_path / NEW_FILE_NAME).exists()
    assert not removable.exists()


def test_force_overwrites_transcript_file_with_the_same_name(tmp_path: Path) -> None:
    _existing_transcript(tmp_path, NEW_FILE_NAME)

    [result] = run(_source(), tmp_path, "https://youtu.be/dQw4w9WgXcQ", force=True)

    assert result.status is VideoStatus.CREATED
    assert [p.name for p in tmp_path.iterdir()] == [NEW_FILE_NAME]
    assert "## Transcript" in (tmp_path / NEW_FILE_NAME).read_text()


def test_force_without_existing_video_behaves_like_a_normal_create(tmp_path: Path) -> None:
    store = FakeDigestStore()

    [result] = run(
        _source(), tmp_path, "https://youtu.be/dQw4w9WgXcQ", digest_store=store, force=True
    )

    assert result.status is VideoStatus.CREATED
    assert store.created == ["dQw4w9WgXcQ"]
    assert store.replaced == []
    assert [p.name for p in tmp_path.iterdir()] == [NEW_FILE_NAME]


def test_force_keeps_old_transcript_file_when_digest_store_fails(tmp_path: Path) -> None:
    old = _existing_transcript(tmp_path)

    [result] = run(
        _source(),
        tmp_path,
        "https://youtu.be/dQw4w9WgXcQ",
        digest_store=FakeDigestStore(error="Notes is not reachable"),
        force=True,
    )

    assert result.status is VideoStatus.FAILED
    assert [p.name for p in tmp_path.iterdir()] == [OLD_FILE_NAME]
    assert old.read_text() == "old transcript"


def test_force_reuses_cache_replaces_digest_and_removes_old_file_and_cache_entry(
    tmp_path: Path,
) -> None:
    source = _source()
    run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ", summarizer=FakeSummarizer(error="x"))
    old = _existing_transcript(tmp_path)
    transcriber = FakeTranscriber()
    store = FakeDigestStore()

    [result] = run(
        source,
        tmp_path,
        "https://youtu.be/dQw4w9WgXcQ",
        transcriber=transcriber,
        digest_store=store,
        force=True,
    )

    assert result.status is VideoStatus.CREATED
    assert len(source.fetched_captions) == 1
    assert source.downloaded_audio == []
    assert transcriber.audio_existed == []
    assert store.replaced == ["dQw4w9WgXcQ"]
    assert not old.exists()
    assert not cache_dir_for(tmp_path).exists() or list(cache_dir_for(tmp_path).iterdir()) == []
