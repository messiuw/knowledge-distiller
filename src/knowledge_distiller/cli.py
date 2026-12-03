"""The `distill` command: parses arguments, wires real adapters and reports per-Video results."""

import argparse
import shutil
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path

from knowledge_distiller.cache import TRANSCRIPT_CACHE_DIR
from knowledge_distiller.config import CONFIG_PATH, ConfigError, load_config
from knowledge_distiller.notes import AppleNotesDigestStore
from knowledge_distiller.pipeline import Options, VideoResult, VideoStatus, distill
from knowledge_distiller.summarizer import ClaudeSummarizer
from knowledge_distiller.tool_check import find_missing_tools
from knowledge_distiller.whisper import WhisperCppTranscriber
from knowledge_distiller.youtube import YtDlpVideoSource


def main(
    argv: list[str] | None = None,
    *,
    config_path: Path = CONFIG_PATH,
    which: Callable[[str], str | None] = shutil.which,
) -> int:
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

    try:
        config = load_config(config_path)
    except ConfigError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 1
    missing_tools = find_missing_tools(which)
    if missing_tools:
        for tool in missing_tools:
            print(
                f"Missing required tool {tool.name}. Install it with: {tool.install_command}",
                file=sys.stderr,
            )
        return 1

    results = distill(
        args.urls,
        Options(
            transcribe=args.transcribe,
            force=args.force,
            min_key_points=config.min_key_points,
            max_key_points=config.max_key_points,
        ),
        video_source=YtDlpVideoSource(),
        transcriber=WhisperCppTranscriber(model=config.whisper_model),
        summarizer=ClaudeSummarizer(config.min_key_points, config.max_key_points),
        digest_store=AppleNotesDigestStore(config.notes_folder, config.notes_timeout_seconds),
        transcript_dir=config.transcript_folder,
        cache_dir=TRANSCRIPT_CACHE_DIR,
        today=date.today(),
        progress=_print_progress,
    )
    for result in results:
        print(_result_line(result))
    return exit_code(results)


def _print_progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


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
