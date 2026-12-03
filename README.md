# knowledge-distiller

`distill` turns a YouTube Video into a Digest in Apple Notes (see `GLOSSARY.md`).

## Install

```bash
uv tool install .
```

## Usage

```bash
distill https://www.youtube.com/watch?v=<id>
```

Without manual captions in the Video's original language (or with `--transcribe`), the audio is transcribed locally with whisper.cpp; the `large-v3-turbo` model is downloaded on first use into `~/Library/Caches/knowledge-distiller/`. Requires `brew install ffmpeg whisper-cpp`.

The Digest (German Summary and Key Points, produced via `claude -p`) is written to the "Knowledge Distiller" folder of the iCloud account in Apple Notes; the Transcript goes to `Knowledge Distiller/Transcripts` in iCloud Drive.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
```
