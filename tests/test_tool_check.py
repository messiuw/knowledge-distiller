from knowledge_distiller.tool_check import RequiredTool, find_missing_tools


def test_nothing_is_missing_when_all_tools_are_found() -> None:
    assert find_missing_tools(lambda name: f"/usr/bin/{name}") == []


def test_reports_each_missing_tool_with_its_install_command() -> None:
    assert find_missing_tools(lambda name: None) == [
        RequiredTool("ffmpeg", "brew install ffmpeg"),
        RequiredTool("whisper-cli", "brew install whisper-cpp"),
        RequiredTool("claude", "curl -fsSL https://claude.ai/install.sh | bash"),
    ]


def test_reports_only_the_missing_tools() -> None:
    found = {"ffmpeg": "/opt/homebrew/bin/ffmpeg", "claude": "/usr/local/bin/claude"}

    assert find_missing_tools(found.get) == [
        RequiredTool("whisper-cli", "brew install whisper-cpp")
    ]
