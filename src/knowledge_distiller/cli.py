"""The `distill` command: parses arguments, wires real adapters and reports per-Video results."""

import argparse
import sys
from datetime import date
from pathlib import Path

from knowledge_distiller.pipeline import VideoResult, VideoStatus, distill
from knowledge_distiller.youtube import YtDlpVideoSource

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
    args = parser.parse_args(argv)

    results = distill(
        args.urls,
        video_source=YtDlpVideoSource(),
        transcript_dir=DEFAULT_TRANSCRIPT_DIR,
        today=date.today(),
    )
    for result in results:
        print(_result_line(result))
    return 1 if any(r.status is VideoStatus.FAILED for r in results) else 0


def _result_line(result: VideoResult) -> str:
    if result.status is VideoStatus.CREATED:
        return f"created  {result.video_id}  {result.transcript_file}"
    return f"failed   {result.video_id or result.url}  {result.reason}"


if __name__ == "__main__":
    sys.exit(main())
