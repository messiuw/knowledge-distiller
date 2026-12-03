from pathlib import Path

import pytest
from fakes import MANUAL_EN, FakeSummarizer, FakeTranscriber, FakeVideoSource, run

from knowledge_distiller.pipeline import CaptionTrack, Segment, VideoStatus

URL = "https://youtu.be/dQw4w9WgXcQ"


def transcript_text(path: Path | None) -> str:
    assert path is not None
    return path.read_text()


@pytest.mark.parametrize(
    ("language", "tracks"),
    [
        pytest.param("en", {}, id="no captions at all"),
        pytest.param(
            "en", {CaptionTrack("en", automatic=True): [Segment(0.0, "auto")]}, id="only auto"
        ),
        pytest.param(
            "en",
            {CaptionTrack("de", automatic=False): [Segment(0.0, "Übersetzung")]},
            id="only a translation",
        ),
        pytest.param(None, {MANUAL_EN: [Segment(0.0, "Hello.")]}, id="unknown original language"),
    ],
)
def test_transcribes_audio_when_no_suitable_captions_exist(
    tmp_path: Path, language: str | None, tracks: dict[CaptionTrack, list[Segment]]
) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", language=language, tracks=tracks)
    transcriber = FakeTranscriber(
        language="de", segments=[Segment(0.0, "Hallo zusammen."), Segment(42.0, "Weiter.")]
    )

    [result] = run(source, tmp_path, URL, transcriber=transcriber)

    assert result.status is VideoStatus.CREATED
    assert transcriber.audio_existed == [True]
    content = transcript_text(result.transcript_file)
    assert "- Language: de\n- Source: Whisper\n" in content
    assert content.endswith("## Transcript\n\n[00:00] Hallo zusammen.\n\n[00:42] Weiter.\n")
    assert "auto" not in content
    assert "Übersetzung" not in content


def test_uses_captions_without_transcribing_when_they_exist(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hello.")]})
    transcriber = FakeTranscriber()

    [result] = run(source, tmp_path, URL, transcriber=transcriber)

    assert "- Source: captions\n" in transcript_text(result.transcript_file)
    assert transcriber.audio_existed == []
    assert source.downloaded_audio == []


def test_transcribe_option_uses_whisper_even_when_captions_exist(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Caption text.")]})
    transcriber = FakeTranscriber(language="en", segments=[Segment(0.0, "Whisper text.")])

    [result] = run(source, tmp_path, URL, transcriber=transcriber, transcribe=True)

    assert result.status is VideoStatus.CREATED
    content = transcript_text(result.transcript_file)
    assert "- Language: en\n- Source: Whisper\n" in content
    assert "[00:00] Whisper text.\n" in content
    assert "Caption text." not in content
    assert source.fetched_captions == []


def test_downloaded_audio_is_deleted_after_transcription(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ")

    [result] = run(source, tmp_path / "Transcripts", URL)

    assert result.status is VideoStatus.CREATED
    [audio] = source.downloaded_audio
    assert not audio.exists()
    assert not audio.parent.exists()


def test_transcriber_failure_fails_without_writing_and_deletes_audio(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ")

    [result] = run(source, tmp_path, URL, transcriber=FakeTranscriber(error="model missing"))

    assert result.status is VideoStatus.FAILED
    assert result.reason == "Transcription failed: model missing"
    assert list(tmp_path.iterdir()) == []
    [audio] = source.downloaded_audio
    assert not audio.exists()


def test_audio_download_failure_is_reported(tmp_path: Path) -> None:
    source = FakeVideoSource(audio_error="Could not download audio: HTTP 403")
    source.add("dQw4w9WgXcQ")
    transcriber = FakeTranscriber()

    [result] = run(source, tmp_path, URL, transcriber=transcriber)

    assert result.status is VideoStatus.FAILED
    assert result.reason == "Could not download audio: HTTP 403"
    assert transcriber.audio_existed == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "segments",
    [pytest.param([], id="no segments"), pytest.param([Segment(0.0, "  ")], id="blank text")],
)
def test_transcription_without_text_fails_before_summarizing(
    tmp_path: Path, segments: list[Segment]
) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ")
    summarizer = FakeSummarizer()

    [result] = run(
        source,
        tmp_path,
        URL,
        transcriber=FakeTranscriber(segments=segments),
        summarizer=summarizer,
    )

    assert result.status is VideoStatus.FAILED
    assert result.reason == "Transcript has no text"
    assert summarizer.transcripts == []
    assert list(tmp_path.iterdir()) == []
