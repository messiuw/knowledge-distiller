"""Command line entry point: a thin wrapper around the Distill pipeline."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from knowledge_distiller.models import ResultStatus
from knowledge_distiller.pipeline import distill
from knowledge_distiller.video_source import YtDlpVideoSource

DEFAULT_TRANSCRIPT_DIR = (
    Path.home()
    / "Library/Mobile Documents/com~apple~CloudDocs"
    / "Knowledge Distiller/Transcripts"
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="distill", description="Distill YouTube Videos into Transcript files."
    )
    parser.add_argument("urls", nargs="+", metavar="url", help="YouTube Video URL")
    args = parser.parse_args(argv)

    results = distill(
        args.urls,
        video_source=YtDlpVideoSource(),
        transcript_dir=DEFAULT_TRANSCRIPT_DIR,
    )
    for result in results:
        label = result.video_id or result.url
        print(f"{result.status.value}: {label}: {result.message}")
    failed = any(r.status is ResultStatus.FAILED for r in results)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
