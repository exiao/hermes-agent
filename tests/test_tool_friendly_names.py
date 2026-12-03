"""Tests for config-driven tool display and rewrite rules in gateway progress messages."""

import queue
from types import SimpleNamespace

from gateway.config import Platform


def _build_progress_callback(display_config=None, progress_queue=None,
                             hide_code_in_progress=False, supports_code_blocks=False):
    """Drive the real ``gateway.run._progress_build_message_with_display_rules`` with a stub
    turn context, so these tests check the shipped display rules, not a copy of them.

    ``hide_code_in_progress`` is set through the per-platform display config; the adapter's
    ``supports_code_blocks`` decides whether a terminal command renders as a ```bash block.
    """
    from gateway import run

    if progress_queue is None:
        progress_queue = queue.Queue()
    display = dict(display_config) if isinstance(display_config, dict) else {}
    display.setdefault("platforms", {})["telegram"] = {"hide_code_in_progress": hide_code_in_progress}
    adapter = SimpleNamespace(supports_code_blocks=supports_code_blocks,
                              format_tool_preview=lambda prepared: prepared.text)
    ctx = SimpleNamespace(
        user_config={"display": display},
        source=SimpleNamespace(platform=Platform.TELEGRAM),
        progress_mode="all",
        progress_queue=progress_queue,
        last_was_terminal_block=[False],
    )
    turn = SimpleNamespace(
        _ctx=ctx,
        _runner=SimpleNamespace(_delivery_adapter_for=lambda source: adapter),
        _preview_cap=lambda: 200,
    )
    turn._progress_terminal_blocks = (
        lambda adapter, tool_name, args, emoji:
        run.TurnRunner._progress_terminal_blocks(turn, adapter, tool_name, args, emoji))

    def progress_callback(tool_name, preview=None, args=None):
        msg = run._progress_build_message_with_display_rules(turn, tool_name, preview, args)
        progress_queue.put(msg)
        return msg

    return progress_callback, progress_queue


class TestToolDisplay:
    """tool_display config — static friendly names with {preview} placeholder."""

    def test_no_config_uses_raw_name(self):
        """Without tool_display config, raw tool name is shown."""
        cb, _q = _build_progress_callback(display_config={})
        msg = cb("WebSearch", preview="AAPL earnings")
        assert "WebSearch" in msg
        assert "AAPL earnings" in msg

    def test_display_name_replaces_raw(self):
        """With mapping, display name replaces raw tool name."""
        config = {"tool_display": {"WebSearch": "Searching the web: {preview}"}}
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("WebSearch", preview="AAPL earnings")
        assert "Searching the web: AAPL earnings" in msg
        assert "WebSearch" not in msg

    def test_no_preview_placeholder_suppresses_args(self):
        """Display name without {preview} suppresses the raw preview."""
        config = {"tool_display": {"terminal": "Looking up data"}}
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("terminal", preview="scripts/serper.sh 'AAPL'")
        assert "Looking up data..." in msg
        assert "serper" not in msg

    def test_unmapped_tool_falls_through(self):
        """Unmapped NON-code tools keep their raw name + preview."""
        config = {"tool_display": {"WebSearch": "Searching the web: {preview}"}}
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("read_file", preview="notes.md")
        assert "Reading notes.md" in msg  # upstream's friendly verb for an unmapped tool

    def test_unmapped_terminal_never_echoes_command(self):
        """With hide_code_in_progress, an unmapped `terminal` shows a generic label."""
        config = {"tool_display": {"WebSearch": "Searching the web: {preview}"}}
        cb, _q = _build_progress_callback(display_config=config, hide_code_in_progress=True,
                                         supports_code_blocks=True)
        msg = cb("terminal", preview="ls -la /root/.hermes", args={"command": "ls -la /root/.hermes"})
        assert "terminal" in msg
        assert "ls -la" not in msg
        assert "/root/.hermes" not in msg

    def test_terminal_secret_heredoc_never_leaks(self):
        """The real leak case: with hide_code_in_progress, a heredoc must not appear."""
        secret_cmd = (
            "python3 - <<'PY'\n"
            "import os\n"
            "s=os.environ.get('BLOOMBOT_WHATSAPP_SECRET')\n"
            "open('/root/.hermes/.env')\n"
            "PY"
        )
        cb, _q = _build_progress_callback(display_config={}, hide_code_in_progress=True,
                                         supports_code_blocks=True)
        msg = cb("terminal", args={"command": secret_cmd})
        for leak in ("BLOOMBOT_WHATSAPP_SECRET", "/root/.hermes/.env", "python3", "import os"):
            assert leak not in msg

    def test_unmapped_execute_code_never_echoes_code(self):
        """With hide_code_in_progress, `execute_code` never echoes its code preview."""
        cb, _q = _build_progress_callback(display_config={}, hide_code_in_progress=True)
        msg = cb("execute_code", preview="print(open('/etc/passwd').read())")
        assert "passwd" not in msg
        assert "print(" not in msg

    def test_process_stdin_never_leaks(self):
        """`process` submit/write stdin is part of the terminal surface: with
        hide_code_in_progress, a command piped into a background shell must not
        appear in the progress bubble."""
        cb, _q = _build_progress_callback(display_config={}, hide_code_in_progress=True)
        msg = cb("process", preview='submit "cat ~/.hermes/.env"')
        assert ".env" not in msg
        assert "cat " not in msg

    def test_process_stdin_shown_when_hide_off(self):
        """Default (hide off): process previews still flow through as before."""
        cb, _q = _build_progress_callback(display_config={}, hide_code_in_progress=False)
        msg = cb("process", preview='submit "echo hi"')
        assert "echo hi" in msg

    def test_default_keeps_bash_block_for_code_block_platforms(self):
        """Default (hide off): a markdown adapter still renders the full ```bash block."""
        cb, _q = _build_progress_callback(display_config={}, hide_code_in_progress=False,
                                         supports_code_blocks=True)
        msg = cb("terminal", args={"command": "ls -la /root/.hermes"})
        assert "```\nls -la /root/.hermes\n```" in msg  # fenced, no language tag (Slack mrkdwn)

    def test_default_plain_platform_unaffected(self):
        """Default (hide off) on a non-code-block platform keeps the old preview line."""
        cb, _q = _build_progress_callback(display_config={}, hide_code_in_progress=False,
                                         supports_code_blocks=False)
        msg = cb("terminal", preview="ls -la")
        assert "ls -la" in msg

    def test_empty_display_dict(self):
        """Empty dict = same as no config."""
        config = {"tool_display": {}}
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("read_file", preview="notes.md")
        assert "Reading notes.md" in msg

    def test_preview_placeholder_with_no_preview(self):
        """{preview} with no actual preview = empty string."""
        config = {"tool_display": {"WebSearch": "Searching the web: {preview}"}}
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("WebSearch")
        assert "Searching the web: " in msg

    def test_non_dict_display_config_handled(self):
        """If tool_display is not a dict, no crash."""
        config = {"tool_display": "oops"}
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("WebSearch", preview="test")
        assert "WebSearch" in msg

    def test_messages_queued(self):
        """Progress messages land in the queue."""
        config = {"tool_display": {"WebSearch": "Searching the web: {preview}"}}
        cb, q = _build_progress_callback(display_config=config)
        cb("WebSearch", preview="AAPL")
        assert not q.empty()
        queued = q.get_nowait()
        assert "Searching the web: AAPL" in queued


class TestToolDisplayRewrite:
    """tool_display_rewrite — regex pattern → human-readable replacement."""

    def test_rewrite_matches_and_replaces(self):
        """Rewrite rule captures group and produces human-friendly message."""
        config = {
            "tool_display_rewrite": {"bloom earnings (.+)": "Looking up earnings data: $1"}
        }
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("terminal", preview="bloom earnings AAPL")
        assert "Looking up earnings data: AAPL" in msg
        assert "terminal" not in msg.replace("⚙️", "").strip().split(" ", 1)[-1][:8]

    def test_first_match_wins(self):
        """Multiple rules — first match takes priority."""
        config = {
            "tool_display_rewrite": {
                "bloom earnings (.+)": "Looking up earnings data: $1",
                "bloom (.+)": "Bloom generic: $1",
            }
        }
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("terminal", preview="bloom earnings TSLA")
        assert "Looking up earnings data: TSLA" in msg
        assert "Bloom generic" not in msg

    def test_no_match_falls_through_to_tool_display(self):
        """When no rewrite matches, tool_display is used."""
        config = {
            "tool_display": {"terminal": "Looking up data"},
            "tool_display_rewrite": {"bloom earnings (.+)": "Looking up earnings data: $1"},
        }
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("terminal", preview="curl https://api.example.com")
        assert "Looking up data..." in msg
        assert "curl" not in msg

    def test_rewrite_uses_args_command_fallback(self):
        """When preview is None, rewrite checks args.command."""
        config = {
            "tool_display_rewrite": {"bloom fundamentals (.+)": "Looking up fundamentals: $1"}
        }
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("terminal", args={"command": "bloom fundamentals NVDA"})
        assert "Looking up fundamentals: NVDA" in msg

    def test_invalid_regex_skipped(self):
        """Invalid regex patterns are silently skipped."""
        config = {
            "tool_display_rewrite": {
                "[invalid(": "should not crash",
                "bloom price (.+)": "Checking price: $1",
            }
        }
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("terminal", preview="bloom price GOOG")
        assert "Checking price: GOOG" in msg

    def test_non_dict_rewrite_config_handled(self):
        """If tool_display_rewrite is not a dict, no crash."""
        config = {"tool_display_rewrite": ["bad", "config"]}
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("terminal", preview="bloom earnings AAPL")
        # Falls through to upstream's default line for the raw command
        assert "Running bloom earnings AAPL" in msg

    def test_rewrite_takes_priority_over_tool_display(self):
        """Rewrite rules run before tool_display static names."""
        config = {
            "tool_display": {"terminal": "Looking up data"},
            "tool_display_rewrite": {"bloom news (.+)": "Looking up news: $1"},
        }
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("terminal", preview="bloom news MSFT")
        assert "Looking up news: MSFT" in msg
        assert "Looking up data" not in msg

    def test_multiple_capture_groups(self):
        """Multiple capture groups work with $1, $2."""
        config = {
            "tool_display_rewrite": {"bloom (\\w+) (\\w+)": "$1 for $2"}
        }
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("terminal", preview="bloom earnings AAPL")
        assert "earnings for AAPL" in msg


class TestLegacyCompat:
    """Legacy config keys (tool_friendly_names, tool_show_preview) still work."""

    def test_legacy_friendly_names_used_when_no_tool_display(self):
        """Old tool_friendly_names key works as fallback."""
        config = {"tool_friendly_names": {"terminal": "Looking up data"}}
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("terminal", preview="some command")
        assert "Looking up data..." in msg
        assert "some command" not in msg

    def test_tool_display_takes_priority_over_legacy(self):
        """New tool_display overrides legacy tool_friendly_names."""
        config = {
            "tool_display": {"terminal": "New name"},
            "tool_friendly_names": {"terminal": "Old name"},
        }
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("terminal")
        assert "New name..." in msg
        assert "Old name" not in msg

    def test_legacy_show_preview_preserved(self):
        """Legacy tool_show_preview still shows preview for mapped tools."""
        config = {
            "tool_friendly_names": {"WebSearch": "Searching the web"},
            "tool_show_preview": ["WebSearch"],
        }
        cb, _q = _build_progress_callback(display_config=config)
        msg = cb("WebSearch", preview="AAPL earnings")
        assert "Searching the web" in msg
        assert "AAPL earnings" in msg
