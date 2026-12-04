"""Optional user configuration read from a TOML file; built-in defaults apply without it."""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from knowledge_distiller.pipeline import DEFAULT_MAX_KEY_POINTS, DEFAULT_MIN_KEY_POINTS
from knowledge_distiller.whisper import DEFAULT_MODEL

CONFIG_PATH = Path.home() / ".config" / "knowledge-distiller" / "config.toml"

DEFAULT_TRANSCRIPT_DIR = (
    Path.home()
    / "Library"
    / "Mobile Documents"
    / "com~apple~CloudDocs"
    / "Knowledge Distiller"
    / "Transcripts"
)


_MODEL_NAME = re.compile(r"[A-Za-z0-9._-]+")


class ConfigError(Exception):
    """Raised when the config file cannot be read or holds an invalid setting."""


@dataclass(frozen=True)
class Config:
    notes_folder: str = "Knowledge Distiller"
    transcript_folder: Path = DEFAULT_TRANSCRIPT_DIR
    whisper_model: str = DEFAULT_MODEL
    # Generous, so the first-run macOS automation prompt for Notes can be answered.
    notes_timeout_seconds: int = 600
    min_key_points: int = DEFAULT_MIN_KEY_POINTS
    max_key_points: int = DEFAULT_MAX_KEY_POINTS


def load_config(path: Path) -> Config:
    """Read the config file at path; a missing file means all defaults. Unknown keys are
    rejected so typos do not go unnoticed."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return Config()
    except OSError as error:
        raise ConfigError(f"{path}: cannot read config file: {error}") from error
    try:
        data = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: invalid TOML: {error}") from error

    defaults = Config()
    unknown = sorted(set(data) - set(vars(defaults)))
    if unknown:
        raise ConfigError(f"{path}: unknown key '{unknown[0]}'")

    config = Config(
        notes_folder=_text(path, data, "notes_folder", defaults.notes_folder),
        transcript_folder=_absolute_path(
            path, data, "transcript_folder", defaults.transcript_folder
        ),
        whisper_model=_model_name(path, data, "whisper_model", defaults.whisper_model),
        notes_timeout_seconds=_positive_int(
            path, data, "notes_timeout_seconds", defaults.notes_timeout_seconds
        ),
        min_key_points=_positive_int(path, data, "min_key_points", defaults.min_key_points),
        max_key_points=_positive_int(path, data, "max_key_points", defaults.max_key_points),
    )
    if config.max_key_points < config.min_key_points:
        raise ConfigError(
            f"{path}: max_key_points ({config.max_key_points}) must not be less than "
            f"min_key_points ({config.min_key_points})"
        )
    return config


def _text(path: Path, data: dict[str, object], key: str, default: str) -> str:
    value = data.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{path}: '{key}' must be a non-empty string")
    return value


def _absolute_path(path: Path, data: dict[str, object], key: str, default: Path) -> Path:
    folder = Path(_text(path, data, key, str(default))).expanduser()
    if not folder.is_absolute():
        raise ConfigError(f"{path}: '{key}' must be an absolute path (or start with ~)")
    return folder


def _model_name(path: Path, data: dict[str, object], key: str, default: str) -> str:
    """The model name ends up in a file name, so it must not be able to leave the cache folder."""
    name = _text(path, data, key, default)
    if not _MODEL_NAME.fullmatch(name) or ".." in name:
        raise ConfigError(f"{path}: '{key}' may only contain letters, digits, '.', '_' and '-'")
    return name


def _positive_int(path: Path, data: dict[str, object], key: str, default: int) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{path}: '{key}' must be a positive integer")
    return value
