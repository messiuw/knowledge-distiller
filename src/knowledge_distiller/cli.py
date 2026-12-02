"""Command line entry point: a thin wrapper around the Distill pipeline."""

import argparse
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from knowledge_distiller.config import CONFIG_PATH, Config, ConfigError, load_config
from knowledge_distiller.digest_store import AppleNotesDigestStore
from knowledge_distiller.models import ResultStatus, VideoResult
from knowledge_distiller.paths import TRANSCRIPT_CACHE_DIR
from knowledge_distiller.pipeline import Adapters, Folders, Options, distill
from knowledge_distiller.summarizer import ClaudeSummarizer
from knowledge_distiller.tools import missing_tool_messages
from knowledge_distiller.transcriber import WhisperCppTranscriber
from knowledge_distiller.urls import InvalidVideoUrl, extract_video_id
from knowledge_distiller.video_source import YtDlpVideoSource


def _print_adapter_progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _real_adapters(config: Config) -> Adapters:
    return Adapters(
        video_source=YtDlpVideoSource(on_progress=_print_adapter_progress),
        summarizer=ClaudeSummarizer(),
        digest_store=AppleNotesDigestStore(config.notes_folder),
        transcriber=WhisperCppTranscriber(
            model=config.whisper_model, on_progress=_print_adapter_progress
        ),
    )


def _print_result(result: VideoResult) -> None:
    label = result.video_id or result.url
    stream = sys.stderr if result.status is ResultStatus.FAILED else sys.stdout
    print(f"{result.status.value}: {label}: {result.message}", file=stream, flush=True)


def _label(url: str) -> str:
    try:
        return extract_video_id(url)
    except InvalidVideoUrl:
        return url


def _print_progress(url: str, step: str) -> None:
    print(f"{_label(url)}: {step}…", file=sys.stderr, flush=True)


def _print_notice(url: str, text: str) -> None:
    print(f"{_label(url)}: {text}", file=sys.stderr, flush=True)


def main(
    argv: Sequence[str] | None = None,
    adapters: Adapters | None = None,
    cache_dir: Path = TRANSCRIPT_CACHE_DIR,
    which: Callable[[str], str | None] = shutil.which,
    config_path: Path = CONFIG_PATH,
) -> int:
    """Run the CLI and return the exit code: 0 if every Video succeeded, 1 if
    any Video failed, 2 if the configuration is invalid or a required tool is
    missing (nothing is processed then).

    `adapters`, `cache_dir`, `which` and `config_path` are injectable for tests.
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

    try:
        config = load_config(config_path)
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    missing = missing_tool_messages(which)
    if missing:
        for message in missing:
            print(f"error: {message}", file=sys.stderr)
        return 2

    results = distill(
        args.urls,
        Options(transcribe=args.transcribe, force=args.force),
        adapters or _real_adapters(config),
        Folders(transcripts=config.transcript_folder, cache=cache_dir),
        on_result=_print_result,
        on_progress=_print_progress,
        on_notice=_print_notice,
    )
    failed = any(r.status is ResultStatus.FAILED for r in results)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
