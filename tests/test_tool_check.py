from knowledge_distiller.tool_check import MissingTool, find_missing_tools


def test_nothing_is_missing_when_all_tools_are_found() -> None:
    assert find_missing_tools(lambda name: f"/usr/bin/{name}") == []


def test_reports_each_missing_tool_with_its_install_command() -> None:
    assert find_missing_tools(lambda name: None) == [
        MissingTool("ffmpeg", "brew install ffmpeg"),
        MissingTool("whisper-cli", "brew install whisper-cpp"),
        MissingTool("claude", "curl -fsSL https://claude.ai/install.sh | bash"),
    ]


def test_reports_only_the_missing_tools() -> None:
    found = {"ffmpeg": "/opt/homebrew/bin/ffmpeg", "claude": "/usr/local/bin/claude"}

    assert find_missing_tools(found.get) == [MissingTool("whisper-cli", "brew install whisper-cpp")]
