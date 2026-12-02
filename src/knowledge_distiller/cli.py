"""Command line entry point: a thin wrapper around the Distill pipeline."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from knowledge_distiller.models import ResultStatus, VideoResult
from knowledge_distiller.pipeline import Adapters, Options, distill
from knowledge_distiller.video_source import YtDlpVideoSource

DEFAULT_TRANSCRIPT_DIR = (
    Path.home()
    / "Library/Mobile Documents/com~apple~CloudDocs"
    / "Knowledge Distiller/Transcripts"
)


def _print_result(result: VideoResult) -> None:
    label = result.video_id or result.url
    stream = sys.stderr if result.status is ResultStatus.FAILED else sys.stdout
    print(f"{result.status.value}: {label}: {result.message}", file=stream, flush=True)


def main(
    argv: Sequence[str] | None = None,
    adapters: Adapters | None = None,
    transcript_dir: Path = DEFAULT_TRANSCRIPT_DIR,
) -> int:
    """Run the CLI and return the exit code: 1 if any Video failed, else 0.

    `adapters` and `transcript_dir` are injectable for tests.
    """
    parser = argparse.ArgumentParser(
        prog="distill", description="Distill YouTube Videos into Transcript files."
    )
    parser.add_argument("urls", nargs="+", metavar="url", help="YouTube Video URL")
    args = parser.parse_args(argv)

    results = distill(
        args.urls,
        Options(),
        adapters or Adapters(video_source=YtDlpVideoSource()),
        transcript_dir=transcript_dir,
        on_result=_print_result,
    )
    failed = any(r.status is ResultStatus.FAILED for r in results)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
