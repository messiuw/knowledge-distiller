"""Transcriber backed by whisper.cpp (`whisper-cli`), running locally (ADR-0001)."""

import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Mapping
from pathlib import Path

from knowledge_distiller.pipeline import Segment, TranscriberError, TranscriberResult

DEFAULT_MODEL = "large-v3-turbo"
CACHE_DIR = Path.home() / "Library" / "Caches" / "knowledge-distiller"
_MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{model}.bin"


class WhisperCppTranscriber:
    def __init__(self, model: str = DEFAULT_MODEL, cache_dir: Path = CACHE_DIR) -> None:
        self._model = model
        self._model_path = cache_dir / "models" / f"ggml-{model}.bin"

    def transcribe(self, audio: Path) -> TranscriberResult:
        model_path = self._ensure_model()
        with tempfile.TemporaryDirectory(prefix="knowledge-distiller-whisper-") as work:
            wav = Path(work) / "audio.wav"
            output_base = Path(work) / "transcript"
            _run(
                ["ffmpeg", "-nostdin", "-y", "-i", str(audio)]
                + ["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
                "ffmpeg",
            )
            _run(
                ["whisper-cli", "-m", str(model_path), "-f", str(wav), "-l", "auto"]
                + ["-t", str(min(8, os.cpu_count() or 4))]
                + ["-oj", "-of", str(output_base), "-np"],
                "whisper-cli",
            )
            try:
                # whisper.cpp may split a multi-byte character across tokens.
                raw = output_base.with_suffix(".json").read_text(encoding="utf-8", errors="replace")
                data = json.loads(raw)
            except (OSError, json.JSONDecodeError) as error:
                raise TranscriberError(f"could not read whisper-cli output: {error}") from error
        return _parse_output(data)

    def _ensure_model(self) -> Path:
        if self._model_path.exists():
            return self._model_path
        self._model_path.parent.mkdir(parents=True, exist_ok=True)
        partial = self._model_path.with_name(self._model_path.name + ".partial")
        url = _MODEL_URL.format(model=self._model)
        print(f"Downloading Whisper model {self._model} (first use) …", file=sys.stderr)
        try:
            urllib.request.urlretrieve(url, partial)
            partial.replace(self._model_path)
        except OSError as error:
            raise TranscriberError(
                f"could not download Whisper model from {url}: {error}"
            ) from error
        finally:
            partial.unlink(missing_ok=True)
        return self._model_path


def _run(command: list[str], name: str) -> None:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise TranscriberError(f"could not run {name}: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip()[-500:]
        raise TranscriberError(f"{name} exited with status {completed.returncode}: {detail}")


def _parse_output(data: object) -> TranscriberResult:
    if not isinstance(data, Mapping):
        raise TranscriberError("whisper-cli output has an unexpected format")
    result, entries = data.get("result"), data.get("transcription")
    language = result.get("language") if isinstance(result, Mapping) else None
    if not isinstance(language, str) or not isinstance(entries, list):
        raise TranscriberError("whisper-cli output has an unexpected format")
    segments = []
    for entry in entries:
        offsets = entry.get("offsets") if isinstance(entry, Mapping) else None
        start_ms = offsets.get("from") if isinstance(offsets, Mapping) else None
        text = entry.get("text") if isinstance(entry, Mapping) else None
        if not isinstance(start_ms, int) or not isinstance(text, str):
            raise TranscriberError("whisper-cli output has an unexpected format")
        segments.append(Segment(start=start_ms / 1000, text=text))
    return TranscriberResult(language=language, segments=segments)
