from pathlib import Path

import pytest

from knowledge_distiller import cli


def fail_if_distilling(*args: object, **kwargs: object) -> None:
    raise AssertionError("distill must not run")


def test_invalid_config_exits_non_zero_before_processing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "distill", fail_if_distilling)
    config = tmp_path / "config.toml"
    config.write_text("notes_foler = 'x'", encoding="utf-8")

    code = cli.main(["https://youtu.be/dQw4w9WgXcQ"], config_path=config, which=lambda name: name)

    assert code != 0
    error = capsys.readouterr().err
    assert str(config) in error
    assert "notes_foler" in error


def test_missing_tools_exit_non_zero_with_install_commands_before_processing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "distill", fail_if_distilling)

    code = cli.main(
        ["https://youtu.be/dQw4w9WgXcQ"],
        config_path=tmp_path / "missing.toml",
        which=lambda name: None if name == "whisper-cli" else name,
    )

    assert code != 0
    error = capsys.readouterr().err
    assert "whisper-cli" in error
    assert "brew install whisper-cpp" in error
    assert "ffmpeg" not in error
