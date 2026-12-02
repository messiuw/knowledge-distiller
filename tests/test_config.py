from pathlib import Path

import pytest

from knowledge_distiller.config import (
    DEFAULT_NOTES_FOLDER,
    DEFAULT_TRANSCRIPT_FOLDER,
    DEFAULT_WHISPER_MODEL,
    Config,
    ConfigError,
    load_config,
)


def write(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_no_file_gives_defaults(tmp_path):
    config = load_config(tmp_path / "missing.toml")

    assert config == Config()
    assert config.notes_folder == DEFAULT_NOTES_FOLDER
    assert config.transcript_folder == DEFAULT_TRANSCRIPT_FOLDER
    assert config.whisper_model == DEFAULT_WHISPER_MODEL


def test_empty_file_gives_defaults(tmp_path):
    assert load_config(write(tmp_path, "")) == Config()


def test_all_keys_override_defaults(tmp_path):
    path = write(
        tmp_path,
        'notes_folder = "Videos"\n'
        'transcript_folder = "/data/transcripts"\n'
        'whisper_model = "small"\n',
    )

    assert load_config(path) == Config("Videos", Path("/data/transcripts"), "small")


def test_a_single_override_keeps_the_other_defaults(tmp_path):
    config = load_config(write(tmp_path, 'whisper_model = "base"\n'))

    assert config.whisper_model == "base"
    assert config.notes_folder == DEFAULT_NOTES_FOLDER
    assert config.transcript_folder == DEFAULT_TRANSCRIPT_FOLDER


def test_tilde_in_transcript_folder_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config = load_config(write(tmp_path, 'transcript_folder = "~/Transcripts"\n'))

    assert config.transcript_folder == tmp_path / "home" / "Transcripts"


def test_invalid_toml_names_the_file(tmp_path):
    path = write(tmp_path, "notes_folder = \n")

    with pytest.raises(ConfigError, match="config.toml: invalid TOML"):
        load_config(path)


def test_unknown_key_names_file_and_key(tmp_path):
    path = write(tmp_path, 'notes_folde = "x"\n')

    with pytest.raises(ConfigError, match=r"config.toml: unknown key 'notes_folde'"):
        load_config(path)


@pytest.mark.parametrize("line", ["notes_folder = 3", "whisper_model = true"])
def test_wrong_type_names_file_and_key(tmp_path, line):
    path = write(tmp_path, line + "\n")
    key = line.split()[0]

    with pytest.raises(ConfigError, match=rf"config.toml: key '{key}' must be"):
        load_config(path)


def test_empty_string_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="'transcript_folder' must be"):
        load_config(write(tmp_path, 'transcript_folder = ""\n'))


def test_values_are_stored_without_surrounding_whitespace(tmp_path):
    path = write(
        tmp_path,
        'notes_folder = "  Videos "\n'
        'transcript_folder = " /data/t "\n'
        'whisper_model = " small\t"\n',
    )

    assert load_config(path) == Config("Videos", Path("/data/t"), "small")


def test_unknown_user_in_transcript_folder_is_a_config_error(tmp_path):
    path = write(tmp_path, 'transcript_folder = "~no-such-user-kd/x"\n')

    with pytest.raises(ConfigError, match="config.toml: key 'transcript_folder'"):
        load_config(path)


def test_relative_transcript_folder_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="'transcript_folder' must be an absolute"):
        load_config(write(tmp_path, 'transcript_folder = "Transcripts"\n'))


@pytest.mark.parametrize("model", ["../evil", "a/b", "-x", "a b", ".hidden", "ü"])
def test_unsafe_whisper_model_is_rejected(tmp_path, model):
    with pytest.raises(ConfigError, match="config.toml: key 'whisper_model'"):
        load_config(write(tmp_path, f'whisper_model = "{model}"\n'))


@pytest.mark.parametrize("model", ["large-v3-turbo", "base.en", "small_q5"])
def test_usual_whisper_model_names_are_accepted(tmp_path, model):
    config = load_config(write(tmp_path, f'whisper_model = "{model}"\n'))

    assert config.whisper_model == model
