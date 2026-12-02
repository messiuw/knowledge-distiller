from fakes import FakeDigestStore, FakeSummarizer

from knowledge_distiller.cli import main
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


def run(args, tmp_path):
    return main(
        args,
        adapters=Adapters(
            video_source=OneVideoSource(),
            summarizer=FakeSummarizer(),
            digest_store=FakeDigestStore(),
        ),
        transcript_dir=tmp_path,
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
