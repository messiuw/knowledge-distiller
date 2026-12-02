"""Transcriber adapter: narrow interface plus the whisper.cpp implementation."""

import json
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

from knowledge_distiller.models import Segment, Transcription

DEFAULT_MODEL = "large-v3-turbo"
DEFAULT_CACHE_DIR = Path.home() / "Library/Caches/knowledge-distiller"
_MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{}.bin"


class TranscriberError(Exception):
    """The audio could not be transcribed."""


class Transcriber(Protocol):
    def transcribe(self, audio_file: Path) -> Transcription:
        """Transcribe an audio file into timestamped segments and the detected
        language. Raises TranscriberError."""
        ...


class WhisperCppTranscriber:
    """Transcriber backed by whisper.cpp (`whisper-cli`) and ffmpeg.

    Not unit tested; verified manually. The model name is a parameter so the
    configuration can change it.
    """

    def __init__(
        self, model: str = DEFAULT_MODEL, cache_dir: Path = DEFAULT_CACHE_DIR
    ) -> None:
        self._model = model
        self._cache_dir = cache_dir

    def transcribe(self, audio_file: Path) -> Transcription:
        model_path = self._ensure_model()
        with tempfile.TemporaryDirectory(prefix="kd-whisper-") as work:
            wav = Path(work) / "audio.wav"
            self._convert_to_wav(audio_file, wav)
            output_prefix = Path(work) / "result"
            self._run(
                [
                    "whisper-cli",
                    "-m", str(model_path),
                    "-f", str(wav),
                    "-l", "auto",
                    "-oj",
                    "-of", str(output_prefix),
                    "-np",
                ],
                "whisper-cli",
                "install it with: brew install whisper-cpp",
            )  # fmt: skip
            json_file = output_prefix.with_suffix(".json")
            try:
                raw = json_file.read_text(encoding="utf-8")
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
    def _run(command: list[str], name: str, install_hint: str) -> None:
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
        except FileNotFoundError as error:
            raise TranscriberError(f"{name} not found; {install_hint}") from error
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()[-500:]
            raise TranscriberError(
                f"{name} failed (exit code {completed.returncode}): {detail}"
            )

    def _ensure_model(self) -> Path:
        path = self._cache_dir / f"ggml-{self._model}.bin"
        if path.exists():
            return path
        url = _MODEL_URL.format(self._model)
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            # Download to a temporary file in the same folder, then rename, so
            # an interrupted download never leaves a broken model behind.
            with tempfile.NamedTemporaryFile(
                dir=self._cache_dir, suffix=".part", delete=False
            ) as partial:
                partial_path = Path(partial.name)
                try:
                    with urllib.request.urlopen(url, timeout=60) as response:
                        shutil.copyfileobj(response, partial)
                except BaseException:
                    partial_path.unlink(missing_ok=True)
                    raise
            partial_path.replace(path)
        except (OSError, urllib.error.URLError) as error:
            raise TranscriberError(
                f"could not download the Whisper model {self._model!r} from "
                f"{url} into {self._cache_dir}: {error}"
            ) from error
        return path


def _parse_whisper_json(raw: str) -> Transcription:
    """Parse the `-oj` output of whisper-cli: the detected language is at
    `result.language`, segments at `transcription[]` with `offsets.from` in
    milliseconds and `text`."""
    try:
        document = json.loads(raw)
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
    return Transcription(segments, language)
