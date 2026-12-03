"""The `distill` command: parses arguments, wires real adapters and reports per-Video results."""

import argparse
import sys
from datetime import date
from pathlib import Path

from knowledge_distiller.cache import TRANSCRIPT_CACHE_DIR
from knowledge_distiller.notes import AppleNotesDigestStore
from knowledge_distiller.pipeline import Options, VideoResult, VideoStatus, distill
from knowledge_distiller.summarizer import ClaudeSummarizer
from knowledge_distiller.whisper import WhisperCppTranscriber
from knowledge_distiller.youtube import YtDlpVideoSource

NOTES_FOLDER = "Knowledge Distiller"

DEFAULT_TRANSCRIPT_DIR = (
    Path.home()
    / "Library"
    / "Mobile Documents"
    / "com~apple~CloudDocs"
    / "Knowledge Distiller"
    / "Transcripts"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="distill", description="Turn YouTube Videos into Digests."
    )
    parser.add_argument("urls", nargs="+", metavar="URL", help="YouTube Video URL")
    parser.add_argument(
        "--transcribe",
        action="store_true",
        help="always transcribe the audio with Whisper, even when captions exist",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="distill Videos that were already distilled again, replacing Digest and Transcript",
    )
    args = parser.parse_args(argv)

    results = distill(
        args.urls,
        Options(transcribe=args.transcribe, force=args.force),
        video_source=YtDlpVideoSource(),
        transcriber=WhisperCppTranscriber(),
        summarizer=ClaudeSummarizer(),
        digest_store=AppleNotesDigestStore(NOTES_FOLDER),
        transcript_dir=DEFAULT_TRANSCRIPT_DIR,
        cache_dir=TRANSCRIPT_CACHE_DIR,
        today=date.today(),
    )
    for result in results:
        print(_result_line(result))
    return exit_code(results)


def exit_code(results: list[VideoResult]) -> int:
    """Non-zero if any Video failed; skipped Videos are not failures."""
    return 1 if any(r.status is VideoStatus.FAILED for r in results) else 0


def _result_line(result: VideoResult) -> str:
    if result.status is VideoStatus.CREATED:
        line = f"created  {result.video_id}  {result.transcript_file}"
        return f"{line}  (warning: {result.warning})" if result.warning else line
    if result.status is VideoStatus.SKIPPED:
        return f"skipped  {result.video_id}  {result.reason}"
    return f"failed   {result.video_id or result.url}  {result.reason}"


if __name__ == "__main__":
    sys.exit(main())
