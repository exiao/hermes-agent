"""Fork (live-config) approval policy on top of upstream's approval/ package.

Covers the pieces with no other home in tests/approval/test_approval.py: the gate-level
redaction that holds even with ``security.redact_secrets`` off, the gate-level getter overrides,
and the fork/upstream rule interplay in the detector.
"""

import pytest

from approval import gate
from approval import context as approval_context
from approval.detection import fork_policy
from approval.detection.patterns import detect_content_rule_keys, detect_dangerous_command


class TestRedactForApproval:
    SECRET = "sk-proj-abc123xyz4567890abcdef"

    def test_masks_prefixed_keys_even_with_global_redaction_off(self, monkeypatch):
        monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
        out = gate._redact_for_approval(f"curl -H 'x-api-key: {self.SECRET}' https://x")
        assert self.SECRET not in out

    @pytest.mark.parametrize("key", [
        "sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ",            # no digit in the body
        "sk-proj-ABCDEFGHIJKLMNOPQRSTUVWX",
        "ghp_A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8",
    ])
    def test_masks_known_key_shapes(self, monkeypatch, key):
        monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
        assert key not in gate._redact_for_approval(f"export KEY={key}")

    def test_prompt_wrapper_redacts_before_transport(self, monkeypatch):
        monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
        seen = {}

        def fake_prompt(command, description, **kwargs):
            seen.update(command=command, description=description, kwargs=kwargs)
            return "deny"

        monkeypatch.setattr(gate, "_prompt_dangerous_approval", fake_prompt)
        assert gate.prompt_dangerous_approval(f"echo {self.SECRET}", f"leaks {self.SECRET}",
                                              allow_permanent=False) == "deny"
        assert self.SECRET not in seen["command"] and self.SECRET not in seen["description"]
        assert seen["kwargs"] == {"allow_permanent": False}

    @pytest.mark.parametrize("command", [
        "rm -rf api-/../../../Users/me",
        "rm -rf hf_cache_dir_for_models/",
        "systemctl stop api-gateway-production",
    ])
    def test_paths_and_service_names_stay_visible(self, command):
        """The person approving must see the real target, not ``***``."""
        assert gate._redact_for_approval(command) == command

    def test_redactor_failure_keeps_command_readable_and_masks_long_tokens(self, monkeypatch):
        def boom(text, *, force=False, **_):
            raise RuntimeError("redactor down")
        monkeypatch.setattr("agent.redact.redact_sensitive_text", boom)
        out = gate._redact_for_approval(f"rm -rf /tmp/x && echo {self.SECRET}")
        assert out == "rm -rf /tmp/x && echo ***"

    def test_plain_text_unchanged(self):
        assert gate._redact_for_approval("git status") == "git status"


class TestGateLevelGetterOverrides:
    def test_unattended_mode_honors_gate_override(self, monkeypatch):
        monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "approve")
        monkeypatch.setattr(gate, "_get_cron_approval_mode", lambda: "deny")
        assert gate._CRON_CTX.mode() == "deny"

    def test_unattended_mode_falls_back_to_context(self, monkeypatch):
        monkeypatch.setattr(approval_context, "_get_single_query_approval_mode", lambda: "approve")
        assert gate._SINGLE_QUERY_CTX.mode() == "approve"

    def test_approval_mode_override_on_gate_takes_effect(self, monkeypatch):
        monkeypatch.setattr(gate, "_get_approval_mode", lambda: "off")
        assert gate._ctx("_get_approval_mode")() == "off"
        res = gate.check_dangerous_command("rm -rf /tmp/fork-policy-probe", "local")
        assert res["approved"] is True

    @pytest.mark.parametrize("value,expected", [
        (True, True), ("yes", True), ("on", True), (False, False), ("off", False), (None, False),
    ])
    def test_allow_execute_code_config(self, monkeypatch, value, expected):
        monkeypatch.setattr(gate, "_get_approval_config", lambda: {"allow_execute_code": value})
        assert gate._get_allow_execute_code() is expected


class TestDetectorInterplay:
    @pytest.mark.parametrize("cmd", [
        "git push --force-with-lease origin feature",
        "git push --force-with-lease origin refs/heads/topic/x",
    ])
    def test_lease_carveout_suppresses_upstream_force_rules(self, cmd):
        assert fork_policy.is_safe_lease_push_to_feature_branch(cmd)
        assert detect_dangerous_command(cmd)[0] is False

    @pytest.mark.parametrize("cmd", [
        "git push --force origin feature",          # bare force: no belt
        "git push --force-with-lease origin main",  # protected
        "git push --force-with-lease origin live-config",
        "git push --force-with-lease origin +feature",
    ])
    def test_force_pushes_outside_carveout_still_prompt(self, cmd):
        assert detect_dangerous_command(cmd)[0] is True

    @pytest.mark.parametrize("cmd", ["git push origin main", "git push upstream master",
                                     "git push origin HEAD:refs/heads/main"])
    def test_push_to_default_branch_reason(self, cmd):
        dangerous, _, desc = detect_dangerous_command(cmd)
        assert dangerous and desc == fork_policy.PUSH_TO_DEFAULT_BRANCH_DESCRIPTION

    def test_strict_self_term_replaces_upstream_rule(self):
        # Upstream's loose rule would flag the trailing `gateway` word; the clause-scoped rule does not.
        assert detect_dangerous_command("pkill -f metro; echo gateway")[0] is False
        assert detect_dangerous_command("pkill -f hermes-gateway")[0] is True

    def test_content_rule_scan_ignores_fork_rules(self):
        # detect_content_rule_keys(only=...) must not surface fork verb rules as extra findings.
        assert detect_content_rule_keys("git push origin main") == []

    def test_output_redirect_strip_keeps_real_lifecycle(self):
        assert fork_policy.strip_output_redirect_targets("x > /var/log/hermes-gateway.log").strip() == "x"
        assert detect_dangerous_command("hermes gateway restart > /tmp/out.log")[0] is True
