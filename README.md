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

A Video that was already distilled (a Transcript file with its video ID exists) is skipped. With `--force` it is distilled again and its Digest and Transcript file are replaced.

Several URLs can be passed in one call (`distill <url> <url> ...`); each Video gets a `created`, `skipped` or `failed` line, a failing Video does not stop the others, and the exit code is 1 if any Video failed. A finished Transcript is cached in `~/Library/Caches/knowledge-distiller/transcripts/` until its Digest and Transcript file are written, so a retry after a failure does not fetch or transcribe it again. A leftover cached Transcript is reused even with `--force`; delete it from that folder to start fresh.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
```
