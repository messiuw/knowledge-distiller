"""Transcriber adapter: narrow interface plus the whisper.cpp implementation."""

import collections
import http.client
import json
import subprocess
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO, Protocol

from knowledge_distiller.models import Segment, WhisperResult
from knowledge_distiller.paths import WHISPER_MODEL_DIR
from knowledge_distiller.progress import CoarsePercent, parse_whisper_progress

DEFAULT_MODEL = "large-v3-turbo"
_MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{}.bin"


class TranscriberError(Exception):
    """The audio could not be transcribed."""


class Transcriber(Protocol):
    # Name of the Whisper model; a cached Transcript is only reused for the
    # model that produced it.
    model: str

    def transcribe(self, audio_file: Path) -> WhisperResult:
        """Transcribe an audio file into timestamped segments and the detected
        language. Raises TranscriberError."""
        ...


class WhisperCppTranscriber:
    """Transcriber backed by whisper.cpp (`whisper-cli`) and ffmpeg.

    Not unit tested; verified manually. The model name is a parameter so the
    configuration can change it. `on_progress` is told about the first-use model
    download and about the transcription in steps of 10 percent.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        cache_dir: Path = WHISPER_MODEL_DIR,
        on_progress: Callable[[str], None] | None = None,
    ) -> None:
        self.model = model
        self._cache_dir = cache_dir
        self._on_progress = on_progress or (lambda step: None)

    def transcribe(self, audio_file: Path) -> WhisperResult:
        try:
            return self._transcribe(audio_file)
        except TranscriberError:
            raise
        except Exception as error:
            # The adapter contract: callers only ever see TranscriberError.
            raise TranscriberError(f"unexpected error: {error!r}") from error

    def _transcribe(self, audio_file: Path) -> WhisperResult:
        model_path = self._ensure_model()
        with tempfile.TemporaryDirectory(prefix="kd-whisper-") as work:
            wav = Path(work) / "audio.wav"
            self._convert_to_wav(audio_file, wav)
            output_prefix = Path(work) / "result"
            percent = CoarsePercent(
                lambda value: self._on_progress(f"transcribing: {value}%")
            )
            self._run(
                [
                    "whisper-cli",
                    "-m", str(model_path),
                    "-f", str(wav),
                    "-l", "auto",
                    "-oj",
                    "-pp",
                    "-of", str(output_prefix),
                ],
                "whisper-cli",
                "install it with: brew install whisper-cpp",
                on_percent=percent.update,
                failure_note=(
                    f"model file: {model_path}; if it is damaged, delete it "
                    "and run again to download it anew"
                ),
            )  # fmt: skip
            json_file = output_prefix.with_suffix(".json")
            try:
                # whisper.cpp can split multi-byte characters across segments,
                # which yields invalid UTF-8; replace instead of failing.
                raw = json_file.read_bytes().decode("utf-8", errors="replace")
            except OSError as error:
                raise TranscriberError(
                    f"whisper-cli wrote no readable output: {error}"
                ) from error
        return _parse_whisper_json(raw)

    def _convert_to_wav(self, source: Path, target: Path) -> None:
        """whisper.cpp only reads 16 kHz mono WAV."""
        self._run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(source)]
            + ["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(target)],
            "ffmpeg",
            "install it with: brew install ffmpeg",
        )

    @staticmethod
    def _run(
        command: list[str],
        name: str,
        install_hint: str,
        failure_note: str = "",
        on_percent: Callable[[float], None] | None = None,
    ) -> None:
        """Run a command, reading its stderr line by line. Progress lines go to
        `on_percent`; the rest is kept (last lines only) for the error message.
        stdout is only transcript text and is discarded."""
        tail: collections.deque[str] = collections.deque(maxlen=20)
        try:
            with subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            ) as process:
                assert process.stderr is not None
                for line in process.stderr:
                    percent = parse_whisper_progress(line)
                    if percent is not None:
                        if on_percent:
                            on_percent(percent)
                    elif line.strip():
                        tail.append(line.strip())
                returncode = process.wait()
        except FileNotFoundError as error:
            raise TranscriberError(f"{name} not found; {install_hint}") from error
        except OSError as error:
            raise TranscriberError(f"could not run {name}: {error}") from error
        if returncode != 0:
            detail = "\n".join(tail)[-500:]
            message = f"{name} failed (exit code {returncode}): {detail}"
            if failure_note:
                message += f" ({failure_note})"
            raise TranscriberError(message)

    def _ensure_model(self) -> Path:
        path = self._cache_dir / f"ggml-{self.model}.bin"
        if path.exists():
            return path
        url = _MODEL_URL.format(self.model)
        # A fixed name, overwritten on retry, so killed runs leave at most one
        # stale partial file (the model is about 1.6 GB).
        partial_path = path.with_name(path.name + ".part")
        self._on_progress(
            f"downloading Whisper model {self.model!r} (first use only, "
            "this can take a while)"
        )
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    expected = response.headers.get("Content-Length")
                    with partial_path.open("wb") as partial:
                        written = _copy_counting(response, partial)
                _verify_complete(written, expected)
                # Rename only a verified download, so a broken model never
                # looks valid to later runs.
                partial_path.replace(path)
            except BaseException:
                partial_path.unlink(missing_ok=True)
                raise
        except (OSError, http.client.HTTPException, TranscriberError) as error:
            raise TranscriberError(
                f"could not download the Whisper model {self.model!r} from "
                f"{url} into {self._cache_dir}: {error}"
            ) from error
        return path


def _copy_counting(source: BinaryIO, target: BinaryIO) -> int:
    written = 0
    while chunk := source.read(1024 * 1024):
        target.write(chunk)
        written += len(chunk)
    return written


def _verify_complete(written: int, content_length: str | None) -> None:
    """A server that closes early makes http.client return what it has without
    an error, so compare with the announced size."""
    if written == 0:
        raise TranscriberError("the download was empty")
    if content_length is not None and written != int(content_length):
        raise TranscriberError(
            f"the download is incomplete ({written} of {content_length} bytes)"
        )


def _parse_whisper_json(raw: str) -> WhisperResult:
    """Parse the `-oj` output of whisper-cli: the detected language is at
    `result.language`, segments at `transcription[]` with `offsets.from` in
    milliseconds and `text`."""
    try:
        document = json.loads(raw, strict=False)
        language = document["result"]["language"]
        segments = []
        for entry in document["transcription"]:
            text = " ".join(entry["text"].split())
            if text:
                segments.append(Segment(entry["offsets"]["from"] / 1000, text))
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise TranscriberError(
            f"unexpected whisper-cli JSON output: {error!r}"
        ) from error
    if not isinstance(language, str) or not language:
        raise TranscriberError("whisper-cli reported no detected language")
    return WhisperResult(segments, language)
