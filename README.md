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

The Digest (German Summary and Key Points, produced via `claude -p`) is written to the "Knowledge Distiller" folder of the iCloud account in Apple Notes; the Transcript goes to `Knowledge Distiller/Transcripts` in iCloud Drive.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
```
