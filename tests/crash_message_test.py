"""The crash message must send fork users to this fork's tracker, not upstream."""

from idtrackerai.utils.logging_utils import ERROR_MSG

FORK_ISSUES = "https://github.com/mbel-tech/idtrackerai-CYSM/issues"


def _rendered() -> str:
    return ERROR_MSG.format("", "/tmp/idtrackerai.log")


def test_crash_message_points_to_fork_issues():
    assert FORK_ISSUES in _rendered()


def test_crash_message_does_not_ask_for_upstream_reports():
    msg = _rendered()
    assert "info@idtracker.ai" not in msg
    assert "groups.google.com" not in msg


def test_crash_message_still_names_the_log_file():
    assert "/tmp/idtrackerai.log" in _rendered()
