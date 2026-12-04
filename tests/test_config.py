from pathlib import Path

import pytest

from knowledge_distiller.config import DEFAULT_TRANSCRIPT_DIR, Config, ConfigError, load_config


def write_config(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(content, encoding="utf-8")
    return path


def test_missing_file_means_defaults(tmp_path: Path) -> None:
    config = load_config(tmp_path / "missing.toml")

    assert config == Config(
        notes_folder="Knowledge Distiller",
        transcript_folder=DEFAULT_TRANSCRIPT_DIR,
        whisper_model="large-v3-turbo",
        notes_timeout_seconds=600,
        min_key_points=5,
        max_key_points=10,
    )


def test_empty_file_means_defaults(tmp_path: Path) -> None:
    assert load_config(write_config(tmp_path, "")) == load_config(tmp_path / "missing.toml")


def test_overrides_notes_folder(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, 'notes_folder = "Videos"'))

    assert config.notes_folder == "Videos"


def test_overrides_transcript_folder(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, 'transcript_folder = "/data/transcripts"'))

    assert config.transcript_folder == Path("/data/transcripts")


def test_transcript_folder_expands_home(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, 'transcript_folder = "~/Transcripts"'))

    assert config.transcript_folder == Path.home() / "Transcripts"


def test_overrides_whisper_model(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, 'whisper_model = "small"'))

    assert config.whisper_model == "small"


def test_accepts_quantized_whisper_model_name(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, 'whisper_model = "large-v3-turbo-q5_0"'))

    assert config.whisper_model == "large-v3-turbo-q5_0"


def test_overrides_notes_timeout(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, "notes_timeout_seconds = 30"))

    assert config.notes_timeout_seconds == 30


def test_overrides_key_point_bounds(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, "min_key_points = 3\nmax_key_points = 4"))

    assert (config.min_key_points, config.max_key_points) == (3, 4)


def test_overriding_only_max_below_default_min_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="max_key_points"):
        load_config(write_config(tmp_path, "max_key_points = 3"))


@pytest.mark.parametrize(
    ("content", "key"),
    [
        ("notes_folder = 5", "notes_folder"),
        ('notes_folder = ""', "notes_folder"),
        ("transcript_folder = 5", "transcript_folder"),
        ('transcript_folder = "relative/dir"', "transcript_folder"),
        ('whisper_model = "../../x"', "whisper_model"),
        ('whisper_model = "a/b"', "whisper_model"),
        ('whisper_model = "a..b"', "whisper_model"),
        ('whisper_model = ""', "whisper_model"),
        ('notes_timeout_seconds = "soon"', "notes_timeout_seconds"),
        ("notes_timeout_seconds = 0", "notes_timeout_seconds"),
        ("notes_timeout_seconds = true", "notes_timeout_seconds"),
        ("min_key_points = 0", "min_key_points"),
        ("min_key_points = 2.5", "min_key_points"),
        ("min_key_points = 8\nmax_key_points = 7", "max_key_points"),
        ('notes_foler = "Typo"', "notes_foler"),
    ],
)
def test_invalid_value_or_unknown_key_names_file_and_key(
    tmp_path: Path, content: str, key: str
) -> None:
    path = write_config(tmp_path, content)

    with pytest.raises(ConfigError) as error:
        load_config(path)

    assert str(path) in str(error.value)
    assert key in str(error.value)


def test_broken_toml_names_file(tmp_path: Path) -> None:
    path = write_config(tmp_path, "notes_folder = ")

    with pytest.raises(ConfigError, match="config.toml"):
        load_config(path)
