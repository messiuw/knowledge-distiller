"""Optional user configuration: a small TOML file that overrides defaults."""

import re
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


# Becomes part of a file name (ggml-<name>.bin) and a download URL.
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class ConfigError(Exception):
    """The config file exists but cannot be used; the message names the file."""


@dataclass(frozen=True)
class Config:
    notes_folder: str = DEFAULT_NOTES_FOLDER
    transcript_folder: Path = DEFAULT_TRANSCRIPT_FOLDER
    whisper_model: str = DEFAULT_WHISPER_MODEL


def load_config(path: Path) -> Config:
    """Read the config file at `path`; defaults if it does not exist.

    Values are stored with leading and trailing whitespace removed. Raises
    ConfigError for unreadable files, invalid TOML, unknown keys, values that
    are not non-empty strings, a relative `transcript_folder` and an unsafe
    `whisper_model`.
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
        values[key] = value.strip()
    defaults = Config()
    model = values.get("whisper_model", defaults.whisper_model)
    if not _MODEL_NAME.fullmatch(model):
        raise ConfigError(
            f"{path}: key 'whisper_model' must consist of letters, digits, "
            f"'.', '-' and '_', got {model!r}"
        )
    return Config(
        notes_folder=values.get("notes_folder", defaults.notes_folder),
        transcript_folder=(
            _transcript_folder(path, values["transcript_folder"])
            if "transcript_folder" in values
            else defaults.transcript_folder
        ),
        whisper_model=model,
    )


def _transcript_folder(config_path: Path, value: str) -> Path:
    try:
        folder = Path(value).expanduser()
    except RuntimeError as error:  # e.g. "~nobody" for an unknown user
        raise ConfigError(
            f"{config_path}: key 'transcript_folder' cannot be expanded: {error}"
        ) from error
    if not folder.is_absolute():
        raise ConfigError(
            f"{config_path}: key 'transcript_folder' must be an absolute path "
            f"(or start with '~'), got {value!r}"
        )
    return folder
