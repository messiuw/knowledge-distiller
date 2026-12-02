"""Optional user configuration: a small TOML file that overrides defaults."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from knowledge_distiller.transcriber import DEFAULT_MODEL

CONFIG_PATH = Path.home() / ".config/knowledge-distiller/config.toml"

DEFAULT_NOTES_FOLDER = "Knowledge Distiller"
DEFAULT_TRANSCRIPT_FOLDER = (
    Path.home()
    / "Library/Mobile Documents/com~apple~CloudDocs"
    / "Knowledge Distiller/Transcripts"
)
DEFAULT_WHISPER_MODEL = DEFAULT_MODEL


class ConfigError(Exception):
    """The config file exists but cannot be used; the message names the file."""


@dataclass(frozen=True)
class Config:
    notes_folder: str = DEFAULT_NOTES_FOLDER
    transcript_folder: Path = DEFAULT_TRANSCRIPT_FOLDER
    whisper_model: str = DEFAULT_WHISPER_MODEL


def load_config(path: Path) -> Config:
    """Read the config file at `path`; defaults if it does not exist.

    Raises ConfigError for unreadable files, invalid TOML, unknown keys and
    values that are not non-empty strings.
    """
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return Config()
    except OSError as error:
        raise ConfigError(f"{path}: cannot read config file: {error}") from error
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(f"{path}: invalid TOML: {error}") from error

    known = {"notes_folder", "transcript_folder", "whisper_model"}
    for key in data:
        if key not in known:
            raise ConfigError(
                f"{path}: unknown key {key!r} (known keys: {', '.join(sorted(known))})"
            )
    values = {}
    for key, value in data.items():
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{path}: key {key!r} must be a non-empty string")
        values[key] = value
    defaults = Config()
    return Config(
        notes_folder=values.get("notes_folder", defaults.notes_folder),
        transcript_folder=(
            Path(values["transcript_folder"]).expanduser()
            if "transcript_folder" in values
            else defaults.transcript_folder
        ),
        whisper_model=values.get("whisper_model", defaults.whisper_model),
    )
