# knowledge-distiller

Turns a YouTube video into a compact, readable record of its most important content. See `GLOSSARY.md` for the vocabulary and `docs/adr/` for design decisions.

Currently implemented: `distill <url>` takes the Video's manual captions in its original language as the Transcript (without them, or with `--transcribe`, the audio is transcribed locally with whisper.cpp, by default with the model `large-v3-turbo`, language auto-detected), has `claude -p` write a German Summary and 5 to 10 Key Points (each linked to its moment in the Video), stores that Digest in Apple Notes (iCloud account, by default in the folder "Knowledge Distiller", created if missing) and then writes the Transcript to iCloud Drive. Folder names, the Transcript folder and the Whisper model can be changed in an optional config file (see Configuration). If the Notes write fails, no Transcript file is written; if the Transcript write fails after the Digest, running the Video again replaces that Digest.

## Install

Requires macOS (Apple Notes via `osascript`), [Homebrew](https://brew.sh/) (for ffmpeg and whisper.cpp) and [uv](https://docs.astral.sh/uv/).

1. Install the tool:

   ```sh
   git clone https://github.com/messiuw/knowledge-distiller
   cd knowledge-distiller
   uv tool install .
   ```

   Or, without cloning:

   ```sh
   uv tool install git+https://github.com/messiuw/knowledge-distiller
   ```

   If `distill` is not found afterwards, `~/.local/bin` is not on your `PATH`; run `uv tool update-shell` and restart the shell.

   When YouTube changes break downloads, upgrade the tool together with its newest yt-dlp (yt-dlp is not pinned):

   ```sh
   uv tool upgrade knowledge-distiller
   ```

2. Install the tools used for transcription:

   ```sh
   brew install ffmpeg whisper-cpp
   ```

3. Install the `claude` CLI (Claude Code) and log in with your Claude subscription, no API credits needed. Run `claude` once and follow the login prompt:

   ```sh
   curl -fsSL https://claude.ai/install.sh | bash
   ```

`distill` checks at start-up that `ffmpeg`, `whisper-cli` and `claude` are on the `PATH`. If any is missing it prints the install command for each and exits with code 2 without processing anything.

The default Whisper model (`ggml-large-v3-turbo.bin`, about 1.6 GB) is downloaded on first use into `~/Library/Caches/knowledge-distiller/whisper/`.

## Usage

```sh
distill [--transcribe] [--force] <url> [<url> ...]
```

`--transcribe` always uses Whisper, even if manual captions exist. Whisper is also used when the Video's original language cannot be determined, or when its manual captions are empty or unreadable; progress lines on stderr say why. The Transcript header states the source (`captions` or `Whisper`) and the language (detected by Whisper in the latter case). The downloaded audio lives in a temporary directory and is deleted after transcription.

Progress (reading Video information, downloading audio or captions, transcribing, summarizing, writing) is printed to stderr; the audio download and the Whisper transcription report their percentage in steps of 10 percent. A Video longer than three hours triggers a warning (on stderr and in its result line) but is processed normally, in one piece, which can take very long.

Each URL gets one result line (`created`, `skipped` or `failed` with reason); the exit code is 1 if any Video failed and 2 if the configuration is invalid or a required tool is missing. Transcript files go to the Transcript folder (default `~/Library/Mobile Documents/com~apple~CloudDocs/Knowledge Distiller/Transcripts`) as `<YYYY-MM-DD> <title> [<video-id>].md`.

### Options

- `--transcribe`: always transcribe with Whisper, even if manual captions exist.
- `--force`: regenerate Videos that are already distilled (replaces the Digest and Transcript instead of skipping).

On the first run, macOS asks whether the terminal may control Notes. Allow it (afterwards changeable under System Settings › Privacy & Security › Automation), otherwise writing the Digest fails.

## Konfiguration

`distill` funktioniert ohne jede Konfiguration. Um die Standardwerte zu ändern, lege `~/.config/knowledge-distiller/config.toml` an (genau dieser Pfad, auch unter macOS). Alle Schlüssel sind optional und Zeichenketten; das Beispiel zeigt die Standardwerte:

```toml
# Ordner in Apple Notes (iCloud-Account) für die Digests.
notes_folder = "Knowledge Distiller"
# Ordner, in den die Transcript-Dateien geschrieben werden; "~" wird aufgelöst.
transcript_folder = "~/Library/Mobile Documents/com~apple~CloudDocs/Knowledge Distiller/Transcripts"
# Whisper-Modell, wird beim ersten Gebrauch als ggml-<name>.bin heruntergeladen.
whisper_model = "large-v3-turbo"
```

Regeln für die Werte:

- Leerzeichen am Anfang und Ende eines Werts werden entfernt; ein leerer Wert ist ein Fehler.
- `transcript_folder` muss nach dem Auflösen von `~` ein absoluter Pfad sein; relative Pfade werden abgelehnt.
- `whisper_model` darf nur Buchstaben, Ziffern, `.`, `-` und `_` enthalten und muss mit einem Buchstaben oder einer Ziffer beginnen.

Ungültiges TOML, unbekannte Schlüssel, falsche Typen und Verstöße gegen diese Regeln werden mit Datei- und Schlüsselnamen gemeldet; `distill` endet dann mit Exit-Code 2, ohne ein Video zu verarbeiten. Mit einem anderen Whisper-Modell erzeugte Transcripts im Cache werden bei `--transcribe` nicht wiederverwendet.

## Development

```sh
uv sync
uv run ruff check && uv run ruff format --check
uv run pytest
```
