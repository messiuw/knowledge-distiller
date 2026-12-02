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

The Transcript is written to `Knowledge Distiller/Transcripts` in iCloud Drive.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
```
