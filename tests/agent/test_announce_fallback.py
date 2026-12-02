"""Tests for the ``agent.announce_fallback`` config flag.

When ``announce_fallback`` is True the switch notice goes through upstream's live
``fallback_notice.announce_fallback_switch``.  When False (default) it is buffered
with the retry chatter (dropped on successful recovery, flushed on terminal failure)
and held as the hidden notice upstream's turn-start reconciliation reads.

The helper under test, ``AIAgent._announce_or_buffer_fallback``, is bound onto a
lightweight stub rather than importing the full module with its heavy optional deps.
"""

from __future__ import annotations

import re

import pytest


def _load_helper():
    """Extract the real ``_announce_or_buffer_fallback`` method source from
    run_agent.py and bind it onto a stub class, so the test exercises the
    shipped implementation without importing the whole module."""
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[2] / "run_agent.py").read_text()
    m = re.search(
        r"(    def _announce_or_buffer_fallback\(self.*?)(?=\n    (?:async )?def )",
        src,
        re.DOTALL,
    )
    assert m, "could not locate _announce_or_buffer_fallback in run_agent.py"
    ns: dict = {}
    exec("class _Stub:\n" + m.group(1), ns)
    return ns["_Stub"]


@pytest.fixture()
def stub():
    Stub = _load_helper()
    s = Stub()
    s.emitted = []
    s.buffered = []
    s._buffer_diagnostic_status = lambda msg: s.buffered.append(msg)
    return s


@pytest.fixture(autouse=True)
def _live_switch(monkeypatch, stub):
    monkeypatch.setattr("agent.fallback_notice.announce_fallback_switch",
                        lambda agent, msg: agent.emitted.append(msg))


def test_flag_on_emits_live(stub):
    stub._announce_fallback = True
    stub._announce_or_buffer_fallback("⚠️ trying fallback...")
    assert stub.emitted == ["⚠️ trying fallback..."]
    assert stub.buffered == []


def test_flag_off_buffers(stub):
    stub._announce_fallback = False
    stub._announce_or_buffer_fallback("⚠️ trying fallback...")
    assert stub.buffered == ["⚠️ trying fallback..."]
    assert stub.emitted == []
    # Held so a later "primary restored" line is suppressed for a switch the user never saw.
    assert stub._hidden_fallback_notice == "⚠️ trying fallback..."


def test_switch_site_routes_through_flag():
    """try_activate_fallback's switch notice must go through the flag-aware helper, not straight
    to the live announcer (the upstream merge had dropped the buffered path)."""
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[2] / "agent" / "chat_completion_helpers.py").read_text()
    assert "agent._announce_or_buffer_fallback(notice)" in src
    assert "announce_fallback_switch(agent, notice)" not in src


def test_missing_attr_defaults_to_buffer(stub):
    # No _announce_fallback set at all → safe default is buffer (quiet).
    assert not hasattr(stub, "_announce_fallback")
    stub._announce_or_buffer_fallback("⚠️ trying fallback...")
    assert stub.buffered == ["⚠️ trying fallback..."]
    assert stub.emitted == []
