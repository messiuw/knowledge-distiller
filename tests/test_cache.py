from pathlib import Path

from fakes import (
    MANUAL_EN,
    FakeDigestStore,
    FakeSummarizer,
    FakeTranscriber,
    FakeVideoSource,
    cache_dir_for,
    run,
)

from knowledge_distiller.pipeline import Segment, VideoStatus

URL = "https://youtu.be/dQw4w9WgXcQ"
CAPTIONS_ENTRY = "dQw4w9WgXcQ.captions.md"
WHISPER_ENTRY = "dQw4w9WgXcQ.whisper.md"


def _captions_source() -> FakeVideoSource:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hi.")]})
    return source


def _whisper_source() -> FakeVideoSource:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ")
    return source


def _entries(tmp_path: Path) -> list[str]:
    cache = cache_dir_for(tmp_path)
    return sorted(p.name for p in cache.iterdir()) if cache.is_dir() else []


def test_summarizer_failure_keeps_cache_entry_and_writes_nothing_else(tmp_path: Path) -> None:
    store = FakeDigestStore()

    [result] = run(
        _captions_source(),
        tmp_path,
        URL,
        summarizer=FakeSummarizer(error="boom"),
        digest_store=store,
    )

    assert result.status is VideoStatus.FAILED
    assert _entries(tmp_path) == [CAPTIONS_ENTRY]
    assert store.digests == []
    assert list(tmp_path.iterdir()) == []


def test_invalid_summarizer_output_keeps_cache_entry(tmp_path: Path) -> None:
    [result] = run(_captions_source(), tmp_path, URL, summarizer=FakeSummarizer(output="nonsense"))

    assert result.status is VideoStatus.FAILED
    assert _entries(tmp_path) == [CAPTIONS_ENTRY]


def test_digest_store_failure_keeps_cache_entry_and_writes_nothing_else(tmp_path: Path) -> None:
    [result] = run(_whisper_source(), tmp_path, URL, digest_store=FakeDigestStore(error="offline"))

    assert result.status is VideoStatus.FAILED
    assert _entries(tmp_path) == [WHISPER_ENTRY]
    assert list(tmp_path.iterdir()) == []


def test_retry_reuses_cached_whisper_transcript_without_transcribing(tmp_path: Path) -> None:
    source = _whisper_source()
    transcriber = FakeTranscriber(segments=[Segment(0.0, "Cached words.")])
    run(source, tmp_path, URL, transcriber=transcriber, digest_store=FakeDigestStore(error="x"))
    summarizer = FakeSummarizer()

    [result] = run(source, tmp_path, URL, transcriber=transcriber, summarizer=summarizer)

    assert result.status is VideoStatus.CREATED
    assert transcriber.audio_existed == [True]  # only the first run transcribed
    assert len(source.downloaded_audio) == 1
    assert "Cached words." in summarizer.transcripts[0]
    assert result.transcript_file is not None
    assert "Cached words." in result.transcript_file.read_text()


def test_retry_reuses_cached_captions_without_fetching_them(tmp_path: Path) -> None:
    source = _captions_source()
    run(source, tmp_path, URL, summarizer=FakeSummarizer(error="boom"))
    summarizer = FakeSummarizer()

    [result] = run(source, tmp_path, URL, summarizer=summarizer)

    assert result.status is VideoStatus.CREATED
    assert len(source.fetched_captions) == 1
    assert "Hi." in summarizer.transcripts[0]


def test_cache_entry_is_removed_after_success(tmp_path: Path) -> None:
    source = _captions_source()
    run(source, tmp_path, URL, summarizer=FakeSummarizer(error="boom"))

    [result] = run(source, tmp_path, URL)

    assert result.status is VideoStatus.CREATED
    assert _entries(tmp_path) == []


def test_transcribe_option_ignores_cached_captions(tmp_path: Path) -> None:
    source = _captions_source()
    run(source, tmp_path, URL, summarizer=FakeSummarizer(error="boom"))
    transcriber = FakeTranscriber()

    [result] = run(source, tmp_path, URL, transcriber=transcriber, transcribe=True)

    assert result.status is VideoStatus.CREATED
    assert transcriber.audio_existed == [True]
    assert _entries(tmp_path) == []


def test_transcribe_option_uses_cached_whisper_transcript(tmp_path: Path) -> None:
    source = _whisper_source()
    run(source, tmp_path, URL, digest_store=FakeDigestStore(error="x"))
    transcriber = FakeTranscriber()

    [result] = run(source, tmp_path, URL, transcriber=transcriber, transcribe=True)

    assert result.status is VideoStatus.CREATED
    assert transcriber.audio_existed == []
    assert len(source.downloaded_audio) == 1


def test_unwritable_cache_fails_the_video(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(mode=0o500)
    transcript_dir = tmp_path / "Transcripts"

    try:
        [result] = run(_captions_source(), transcript_dir, URL, cache_dir=cache_dir)
    finally:
        cache_dir.chmod(0o700)

    assert result.status is VideoStatus.FAILED
    assert result.reason is not None
    assert result.reason.startswith("Could not write Transcript cache:")
    assert not transcript_dir.exists()
