# knowledge-distiller

Macht aus einem YouTube-Video eine kompakte, gut lesbare Zusammenfassung seiner wichtigsten Inhalte. Die Begriffe (Video, Transcript, Summary, Key Point, Digest) sind in `GLOSSARY.md` definiert, die Designentscheidungen stehen in `docs/adr/`.

Was `distill <url>` macht:

1. **Transcript beschaffen:** Es nimmt die manuellen Untertitel des Videos in seiner Originalsprache. Gibt es keine, oder ist `--transcribe` gesetzt, wird die Tonspur lokal mit whisper.cpp transkribiert (standardmäßig mit dem Modell `large-v3-turbo`, Sprache wird automatisch erkannt).
2. **Zusammenfassen:** `claude -p` schreibt eine deutsche Summary und 5 bis 10 Key Points, jeweils verlinkt auf die passende Stelle im Video.
3. **Digest speichern:** Der Digest landet in Apple Notes (iCloud-Account, standardmäßig im Ordner „Knowledge Distiller“, der bei Bedarf angelegt wird).
4. **Transcript ablegen:** Danach wird das Transcript als Markdown-Datei in iCloud Drive geschrieben.

Notes-Ordner, Transcript-Ordner und Whisper-Modell lassen sich in einer optionalen Konfigurationsdatei ändern (siehe [Konfiguration](#konfiguration)). Schlägt das Schreiben in Notes fehl, wird keine Transcript-Datei geschrieben. Schlägt das Schreiben der Transcript-Datei nach dem Digest fehl, ersetzt ein erneuter Lauf für dieses Video den Digest, statt einen zweiten anzulegen.

## Installation

Voraussetzungen: macOS (Apple Notes wird über `osascript` angesteuert), [Homebrew](https://brew.sh/) (für ffmpeg und whisper.cpp) und [uv](https://docs.astral.sh/uv/).

1. Das Tool installieren:

   ```sh
   git clone https://github.com/messiuw/knowledge-distiller
   cd knowledge-distiller
   uv tool install .
   ```

   Oder ohne Klonen:

   ```sh
   uv tool install git+https://github.com/messiuw/knowledge-distiller
   ```

   Wird `distill` danach nicht gefunden, liegt `~/.local/bin` nicht im `PATH`. Dann `uv tool update-shell` ausführen und die Shell neu starten.

   Wenn Änderungen bei YouTube die Downloads kaputt machen, das Tool zusammen mit dem neuesten yt-dlp aktualisieren (yt-dlp ist nicht auf eine Version festgelegt):

   ```sh
   uv tool upgrade knowledge-distiller
   ```

2. Die Werkzeuge für die Transkription installieren:

   ```sh
   brew install ffmpeg whisper-cpp
   ```

3. Die `claude`-CLI (Claude Code) installieren und mit dem Claude-Abo anmelden; API-Guthaben ist nicht nötig. Danach einmal `claude` starten und der Anmeldung folgen:

   ```sh
   curl -fsSL https://claude.ai/install.sh | bash
   ```

`distill` prüft beim Start, ob `ffmpeg`, `whisper-cli` und `claude` im `PATH` liegen. Fehlt etwas, nennt es für jedes fehlende Werkzeug den Installationsbefehl und endet mit Exit-Code 2, ohne ein Video zu verarbeiten.

Das Standard-Whisper-Modell (`ggml-large-v3-turbo.bin`, etwa 1,6 GB) wird beim ersten Gebrauch nach `~/Library/Caches/knowledge-distiller/whisper/` heruntergeladen.

## Benutzung

```sh
distill [--transcribe] [--force] <url> [<url> ...]
```

Akzeptiert werden alle gängigen YouTube-URL-Formen (watch, youtu.be, shorts, embed, mobil, mit zusätzlichen Parametern oder Zeitmarken). Eine ungültige URL wird gemeldet, ohne die übrigen URLs abzubrechen.

### Optionen

- `--transcribe`: immer mit Whisper transkribieren, auch wenn manuelle Untertitel vorhanden sind.
- `--force`: bereits verarbeitete Videos neu erzeugen. Digest und Transcript-Datei werden ersetzt statt übersprungen.

### Untertitel oder Whisper

Automatisch erzeugte und übersetzte Untertitel werden nie verwendet. Whisper kommt außer bei `--transcribe` auch dann zum Einsatz, wenn sich die Originalsprache des Videos nicht bestimmen lässt oder die manuellen Untertitel leer oder unlesbar sind; die Fortschrittsausgabe nennt den Grund. Der Kopf der Transcript-Datei gibt die Quelle (`captions` oder `Whisper`) und die Sprache an (bei Whisper die erkannte Sprache). Die heruntergeladene Tonspur liegt in einem temporären Verzeichnis und wird nach der Transkription gelöscht.

### Ausgabe und Exit-Codes

Der Fortschritt (Video-Informationen lesen, Tonspur oder Untertitel herunterladen, transkribieren, zusammenfassen, schreiben) wird auf stderr ausgegeben. Download und Whisper-Transkription melden ihren Stand in 10-Prozent-Schritten. Ein Video mit mehr als drei Stunden Länge löst eine Warnung aus (auf stderr und in seiner Ergebniszeile), wird aber normal und am Stück verarbeitet, was sehr lange dauern kann.

Jede URL erhält eine Ergebniszeile: `created`, `skipped` oder `failed` mit Grund. Exit-Codes:

- `0`: alle Videos erstellt oder übersprungen.
- `1`: mindestens ein Video ist gescheitert.
- `2`: die Konfiguration ist ungültig oder ein benötigtes Werkzeug fehlt.

Ein Video gilt als bereits verarbeitet, wenn im Transcript-Ordner eine Transcript-Datei mit seiner Video-ID liegt; ohne `--force` wird es dann übersprungen. Scheitert ein späterer Schritt, bleibt ein fertiges Transcript in `~/Library/Caches/knowledge-distiller/transcripts/` liegen, damit ein erneuter Lauf nicht noch einmal transkribieren muss.

### Ablage

Transcript-Dateien landen im Transcript-Ordner (standardmäßig `~/Library/Mobile Documents/com~apple~CloudDocs/Knowledge Distiller/Transcripts`) unter dem Namen `<JJJJ-MM-TT> <Titel> [<video-id>].md`.

Beim ersten Lauf fragt macOS, ob das Terminal Notes steuern darf. Das muss erlaubt werden (später änderbar unter Systemeinstellungen › Datenschutz & Sicherheit › Automation), sonst schlägt das Schreiben des Digests fehl.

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

## Entwicklung

```sh
uv sync
uv run ruff check && uv run ruff format --check
uv run pytest
```
