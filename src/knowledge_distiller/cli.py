"""Command line entry point: a thin wrapper around the Distill pipeline."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from knowledge_distiller.digest_store import AppleNotesDigestStore
from knowledge_distiller.models import ResultStatus, VideoResult
from knowledge_distiller.paths import TRANSCRIPT_CACHE_DIR
from knowledge_distiller.pipeline import Adapters, Folders, Options, distill
from knowledge_distiller.summarizer import ClaudeSummarizer
from knowledge_distiller.transcriber import WhisperCppTranscriber
from knowledge_distiller.urls import InvalidVideoUrl, extract_video_id
from knowledge_distiller.video_source import YtDlpVideoSource

DEFAULT_TRANSCRIPT_DIR = (
    Path.home()
    / "Library/Mobile Documents/com~apple~CloudDocs"
    / "Knowledge Distiller/Transcripts"
)
DEFAULT_FOLDERS = Folders(
    transcripts=DEFAULT_TRANSCRIPT_DIR, cache=TRANSCRIPT_CACHE_DIR
)
DEFAULT_NOTES_FOLDER = "Knowledge Distiller"


def _print_model_progress(step: str) -> None:
    print(step, file=sys.stderr, flush=True)


def _real_adapters(notes_folder: str = DEFAULT_NOTES_FOLDER) -> Adapters:
    return Adapters(
        video_source=YtDlpVideoSource(),
        summarizer=ClaudeSummarizer(),
        digest_store=AppleNotesDigestStore(notes_folder),
        transcriber=WhisperCppTranscriber(on_progress=_print_model_progress),
    )


def _print_result(result: VideoResult) -> None:
    label = result.video_id or result.url
    stream = sys.stderr if result.status is ResultStatus.FAILED else sys.stdout
    print(f"{result.status.value}: {label}: {result.message}", file=stream, flush=True)


def _print_progress(url: str, step: str) -> None:
    try:
        label = extract_video_id(url)
    except InvalidVideoUrl:
        label = url
    print(f"{label}: {step}…", file=sys.stderr, flush=True)


def main(
    argv: Sequence[str] | None = None,
    adapters: Adapters | None = None,
    folders: Folders = DEFAULT_FOLDERS,
) -> int:
    """Run the CLI and return the exit code: 1 if any Video failed, else 0.

    `adapters` and `folders` are injectable for tests.
    """
    parser = argparse.ArgumentParser(
        prog="distill",
        description="Distill YouTube Videos into Digests and Transcript files.",
    )
    parser.add_argument("urls", nargs="+", metavar="url", help="YouTube Video URL")
    parser.add_argument(
        "--transcribe",
        action="store_true",
        help="always transcribe the audio with Whisper, even if captions exist",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="regenerate Videos that are already distilled (replaces Digest and "
        "Transcript instead of skipping)",
    )
    args = parser.parse_args(argv)

    results = distill(
        args.urls,
        Options(transcribe=args.transcribe, force=args.force),
        adapters or _real_adapters(),
        folders,
        on_result=_print_result,
        on_progress=_print_progress,
    )
    failed = any(r.status is ResultStatus.FAILED for r in results)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
