from fakes import FakeDigestStore, FakeSummarizer, FakeTranscriber

from knowledge_distiller.cli import _real_adapters, main
from knowledge_distiller.config import Config
from knowledge_distiller.models import CaptionTrack, Segment, VideoMetadata
from knowledge_distiller.pipeline import Adapters
from knowledge_distiller.video_source import VideoSourceError


class OneVideoSource:
    """Knows one Video with manual English captions; everything else fails."""

    def get_metadata(self, video_id):
        if video_id != "aaaaaaaaaaa":
            raise VideoSourceError("video unavailable")
        return VideoMetadata(video_id, "Title", "Channel", 60, "en")

    def list_caption_tracks(self, video_id):
        return [CaptionTrack("en", True)]

    def get_caption_segments(self, video_id, track):
        return [Segment(0, "Hello.")]

    def download_audio(self, video_id, directory):
        path = directory / "audio.m4a"
        path.write_bytes(b"audio")
        return path


def everything_installed(tool):
    return f"/usr/local/bin/{tool}"


def run(args, tmp_path, which=everything_installed, config=None, store=None):
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        config or f'transcript_folder = "{tmp_path / "transcripts"}"\n',
        encoding="utf-8",
    )
    return main(
        args,
        adapters=Adapters(
            video_source=OneVideoSource(),
            summarizer=FakeSummarizer(),
            digest_store=store or FakeDigestStore(),
            transcriber=FakeTranscriber(language="de"),
        ),
        cache_dir=tmp_path / "cache",
        which=which,
        config_path=config_path,
    )


def test_exit_code_is_zero_when_every_video_succeeds(tmp_path, capsys):
    assert run(["https://youtu.be/aaaaaaaaaaa"], tmp_path) == 0
    assert capsys.readouterr().out.startswith("created: aaaaaaaaaaa")


def test_exit_code_is_non_zero_when_a_video_fails_and_failure_goes_to_stderr(
    tmp_path, capsys
):
    code = run(
        ["https://youtu.be/aaaaaaaaaaa", "https://youtu.be/bbbbbbbbbbb"], tmp_path
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "created: aaaaaaaaaaa" in captured.out
    assert "failed: bbbbbbbbbbb: video unavailable" in captured.err


def test_transcribe_flag_forces_whisper(tmp_path):
    code = run(["--transcribe", "https://youtu.be/aaaaaaaaaaa"], tmp_path)

    [file] = (tmp_path / "transcripts").iterdir()
    assert code == 0
    text = file.read_text(encoding="utf-8")
    assert "- Source: Whisper" in text
    assert "- Language: de" in text


def test_progress_lines_go_to_stderr_prefixed_with_the_video_id(tmp_path, capsys):
    run(["--transcribe", "https://youtu.be/aaaaaaaaaaa"], tmp_path)

    captured = capsys.readouterr()
    assert "aaaaaaaaaaa: downloading audio…" in captured.err
    assert "downloading audio" not in captured.out


def test_skipped_video_exits_zero_and_force_regenerates(tmp_path, capsys):
    assert run(["https://youtu.be/aaaaaaaaaaa"], tmp_path) == 0
    capsys.readouterr()

    code = run(["https://youtu.be/aaaaaaaaaaa"], tmp_path)

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.startswith("skipped: aaaaaaaaaaa: ")
    assert "--force" in captured.out

    code = run(["--force", "https://youtu.be/aaaaaaaaaaa"], tmp_path)

    assert code == 0
    assert capsys.readouterr().out.startswith("created: aaaaaaaaaaa")
    assert len(list((tmp_path / "transcripts").iterdir())) == 1


def test_missing_tools_name_their_install_commands_and_nothing_is_processed(
    tmp_path, capsys
):
    store = FakeDigestStore()

    code = run(
        ["https://youtu.be/aaaaaaaaaaa"],
        tmp_path,
        which=lambda tool: "/bin/ffmpeg" if tool == "ffmpeg" else None,
        store=store,
    )

    captured = capsys.readouterr()
    assert code != 0
    assert "brew install whisper-cpp" in captured.err
    assert "https://claude.ai/install.sh" in captured.err
    assert "brew install ffmpeg" not in captured.err
    assert captured.out == ""
    assert store.notes == []
    assert not (tmp_path / "transcripts").exists()


def test_transcript_folder_comes_from_the_config_file(tmp_path):
    target = tmp_path / "elsewhere"

    code = run(
        ["https://youtu.be/aaaaaaaaaaa"],
        tmp_path,
        config=f'transcript_folder = "{target}"\n',
    )

    assert code == 0
    assert len(list(target.iterdir())) == 1


def test_invalid_config_exits_non_zero_without_processing(tmp_path, capsys):
    store = FakeDigestStore()

    code = run(
        ["https://youtu.be/aaaaaaaaaaa"],
        tmp_path,
        config="colour = 'blue'\n",
        store=store,
    )

    captured = capsys.readouterr()
    assert code != 0
    assert "config.toml" in captured.err
    assert "'colour'" in captured.err
    assert store.notes == []


def test_long_video_warning_is_printed_to_stderr_without_ellipsis(tmp_path, capsys):
    class LongVideoSource(OneVideoSource):
        def get_metadata(self, video_id):
            return VideoMetadata(video_id, "Title", "Channel", 4 * 3600, "en")

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f'transcript_folder = "{tmp_path / "transcripts"}"\n', encoding="utf-8"
    )

    code = main(
        ["https://youtu.be/aaaaaaaaaaa"],
        adapters=Adapters(
            video_source=LongVideoSource(),
            summarizer=FakeSummarizer(),
            digest_store=FakeDigestStore(),
            transcriber=FakeTranscriber(),
        ),
        cache_dir=tmp_path / "cache",
        which=everything_installed,
        config_path=config_path,
    )

    assert code == 0
    err = capsys.readouterr().err
    assert "aaaaaaaaaaa: warning: Video is 4:00:00 long (over 3 hours)" in err
    assert "may take a long time\n" in err
    assert "may take a long time…" not in err


def test_real_adapters_receive_the_configured_notes_folder_and_whisper_model():
    # Constructing the adapters must not do any I/O (no files, no processes).
    config = Config(notes_folder="Videos", whisper_model="small")

    adapters = _real_adapters(config)

    assert adapters.digest_store._folder_name == "Videos"
    assert adapters.transcriber.model == "small"
