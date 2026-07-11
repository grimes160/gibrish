"""Tests for ISH — the zero-trust execution daemon.

Covers the registered actions, shared-token auth, registry enforcement (the
trust-anchor invariants), tier gating, real subprocess execution, the v0.2
SSH transport (host targets, argv wrapping, quoting), and the request_id
audit spine.

Run from repo root:  pytest gibrish/tests/test_ish.py -v
"""

import os
import sys
import uuid

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ish")
)

import pytest
from fastapi.testclient import TestClient

import audit
import executor
import registry
import server
from executor import execute

CT126 = {"name": "ct126", "address": "192.0.2.46", "user": "ish"}

TOKEN = "test-token-123"
AUTH = {"X-ISH-Token": TOKEN}
VALID_BODY = {"action": "get_service_status", "params": {"service": "jobspy"}}


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    """Set a known token and keep audit shipping off the network."""
    monkeypatch.setenv("ISH_TOKEN", TOKEN)
    monkeypatch.setattr(audit, "_ship", lambda event, line: None)


@pytest.fixture
def client():
    return TestClient(server.app)


@pytest.fixture
def fake_execute(monkeypatch):
    """Replace the executor; record the argv/timeout/host ISH actually built."""
    calls = []

    def _fake(argv, timeout, host=None):
        calls.append({"argv": argv, "timeout": timeout, "host": host})
        return {
            "status": "completed",
            "exit_code": 0,
            "stdout": "active",
            "stderr": "",
            "duration_ms": 1.0,
        }

    monkeypatch.setattr(server, "execute", _fake)
    return calls


@pytest.fixture
def audit_events(monkeypatch):
    events = []

    def _capture(event, request_id, **fields):
        events.append({"event": event, "request_id": request_id, **fields})

    monkeypatch.setattr(server.audit, "emit", _capture)
    return events


class TestRegistry:
    def test_registry_loads_auto_actions(self):
        assert sorted(server.REGISTRY) == [
            "get_service_logs",
            "get_service_status",
            "restart_service",
            "run_curator",
        ]
        spec = server.REGISTRY["get_service_status"]
        assert spec["tier"] == "auto"
        assert spec["params"]["service"]["enum"] == [
            "jobspy",
            "jobspy.service",
            "jobspy-scrape.service",
            "jobspy-scrape.timer",
            "jobspy-curator.service",
            "jobspy-curator-bebop.service",
        ]
        assert spec["timeout"] == 10
        # v0.2: host is inlined from the hosts table at load time
        assert spec["host"] == CT126

    def test_resolve_builds_argv_from_registry_template(self):
        argv, spec = registry.resolve(
            "get_service_status", {"service": "jobspy"}, server.REGISTRY
        )
        assert argv == ["systemctl", "is-active", "jobspy"]

    def test_unknown_action_rejected(self):
        with pytest.raises(registry.ValidationError, match="unknown action"):
            registry.resolve("reboot_host", {}, server.REGISTRY)

    def test_value_outside_enum_rejected(self):
        with pytest.raises(registry.ValidationError, match="not in allowed values"):
            registry.resolve(
                "get_service_status", {"service": "sshd"}, server.REGISTRY
            )

    def test_injection_attempt_rejected_by_enum(self):
        for evil in (
            "dashboard; rm -rf /",
            "dashboard && reboot",
            "dashboard$(reboot)",
            "dashboard ",
        ):
            with pytest.raises(registry.ValidationError):
                registry.resolve(
                    "get_service_status", {"service": evil}, server.REGISTRY
                )

    def test_extra_param_rejected(self):
        with pytest.raises(registry.ValidationError, match="param mismatch"):
            registry.resolve(
                "get_service_status",
                {"service": "jobspy", "flags": "--force"},
                server.REGISTRY,
            )

    def test_missing_param_rejected(self):
        with pytest.raises(registry.ValidationError, match="param mismatch"):
            registry.resolve("get_service_status", {}, server.REGISTRY)

    def test_malformed_registry_refused(self, tmp_path):
        bad = tmp_path / "actions.yaml"
        bad.write_text(
            "actions:\n"
            "  nuke:\n"
            "    description: x\n"
            "    tier: yolo\n"
            "    params: {}\n"
            "    command: rm -rf /\n"
            "    timeout: 5\n"
        )
        with pytest.raises(registry.RegistryError, match="invalid tier"):
            registry.load_registry(str(bad))

    def test_undeclared_placeholder_refused(self, tmp_path):
        bad = tmp_path / "actions.yaml"
        bad.write_text(
            "actions:\n"
            "  a:\n"
            "    description: x\n"
            "    tier: auto\n"
            "    params: {}\n"
            "    command: \"echo {mystery}\"\n"
            "    timeout: 5\n"
        )
        with pytest.raises(registry.RegistryError, match="undeclared"):
            registry.load_registry(str(bad))

    def test_undeclared_host_refused(self, tmp_path):
        bad = tmp_path / "actions.yaml"
        bad.write_text(
            "hosts:\n"
            "  ct120: {address: 192.0.2.40, user: ish}\n"
            "actions:\n"
            "  a:\n"
            "    description: x\n"
            "    tier: auto\n"
            "    host: ct999\n"
            "    params: {}\n"
            "    command: \"true\"\n"
            "    timeout: 5\n"
        )
        with pytest.raises(registry.RegistryError, match="not declared in hosts"):
            registry.load_registry(str(bad))

    def test_malformed_host_refused(self, tmp_path):
        bad = tmp_path / "actions.yaml"
        bad.write_text(
            "hosts:\n"
            "  ct120: {address: 192.0.2.40}\n"  # no user
            "actions: {}\n"
        )
        with pytest.raises(registry.RegistryError, match="'user'"):
            registry.load_registry(str(bad))

    def test_hostless_action_stays_local(self, tmp_path):
        ok = tmp_path / "actions.yaml"
        ok.write_text(
            "actions:\n"
            "  a:\n"
            "    description: x\n"
            "    tier: auto\n"
            "    params: {}\n"
            "    command: \"true\"\n"
            "    timeout: 5\n"
        )
        actions = registry.load_registry(str(ok))
        assert "host" not in actions["a"]


class TestAuth:
    def test_health_needs_no_auth(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert sorted(body["actions"]) == [
            "get_service_logs",
            "get_service_status",
            "restart_service",
            "run_curator",
        ]

    def test_missing_token_rejected(self, client):
        resp = client.post("/execute", json=VALID_BODY)
        assert resp.status_code == 401

    def test_wrong_token_rejected(self, client):
        resp = client.post(
            "/execute", json=VALID_BODY, headers={"X-ISH-Token": "nope"}
        )
        assert resp.status_code == 401

    def test_unconfigured_token_fails_closed(self, client, monkeypatch):
        monkeypatch.delenv("ISH_TOKEN")
        resp = client.post("/execute", json=VALID_BODY, headers=AUTH)
        assert resp.status_code == 503


class TestExecuteEndpoint:
    def test_valid_request_executes_registry_command(self, client, fake_execute):
        resp = client.post("/execute", json=VALID_BODY, headers=AUTH)
        assert resp.status_code == 200
        body = resp.json()
        # argv comes from the registry template, never the payload; the
        # target comes from the registry hosts table, never the payload
        assert fake_execute == [
            {
                "argv": ["systemctl", "is-active", "jobspy"],
                "timeout": 10,
                "host": CT126,
            }
        ]
        assert body["action"] == "get_service_status"
        assert body["tier"] == "auto"
        assert body["host"] == "ct126"
        assert body["status"] == "completed"
        assert body["stdout"] == "active"
        uuid.UUID(body["request_id"])  # well-formed, ISH-generated

    def test_request_ids_are_unique(self, client, fake_execute):
        ids = {
            client.post("/execute", json=VALID_BODY, headers=AUTH).json()[
                "request_id"
            ]
            for _ in range(5)
        }
        assert len(ids) == 5

    def test_unknown_action_400(self, client, fake_execute):
        resp = client.post(
            "/execute",
            json={"action": "reboot_host", "params": {}},
            headers=AUTH,
        )
        assert resp.status_code == 400
        assert fake_execute == []

    def test_bad_param_400_and_never_executes(self, client, fake_execute):
        resp = client.post(
            "/execute",
            json={"action": "get_service_status", "params": {"service": "sshd"}},
            headers=AUTH,
        )
        assert resp.status_code == 400
        assert fake_execute == []

    def test_payload_cannot_smuggle_extra_fields(self, client, fake_execute):
        # extra="forbid" — a payload trying to supply its own command/tier
        # is rejected at the schema boundary
        resp = client.post(
            "/execute",
            json={**VALID_BODY, "command": "rm -rf /", "tier": "auto"},
            headers=AUTH,
        )
        assert resp.status_code == 422
        assert fake_execute == []

    def test_typed_confirmation_tier_not_implemented(
        self, client, fake_execute, monkeypatch
    ):
        fake_registry = dict(server.REGISTRY)
        fake_registry["reformat_disk"] = {
            "description": "destructive placeholder",
            "tier": "typed-confirmation",
            "params": {"disk": {"enum": ["sdz"]}},
            "command": "mkfs {disk}",
            "timeout": 30,
        }
        monkeypatch.setattr(server, "REGISTRY", fake_registry)
        resp = client.post(
            "/execute",
            json={"action": "reformat_disk", "params": {"disk": "sdz"}},
            headers=AUTH,
        )
        assert resp.status_code == 501
        assert fake_execute == []


class TestExecutor:
    def test_real_subprocess_completed(self):
        result = execute(["echo", "hi"], timeout=5)
        assert result["status"] == "completed"
        assert result["exit_code"] == 0
        assert result["stdout"] == "hi"

    def test_nonzero_exit_still_completed(self):
        # systemctl is-active exits nonzero for inactive — that is a valid
        # answer, not an execution failure
        result = execute(["false"], timeout=5)
        assert result["status"] == "completed"
        assert result["exit_code"] == 1

    def test_timeout_enforced(self):
        result = execute(["sleep", "5"], timeout=0.2)
        assert result["status"] == "timeout"
        assert result["exit_code"] is None

    def test_missing_binary_reported_as_error(self):
        result = execute(["definitely-not-a-real-binary-xyz"], timeout=5)
        assert result["status"] == "error"


class TestSSHTransport:
    def test_ssh_argv_shape(self):
        argv = executor._ssh_argv(["systemctl", "is-active", "jobspy"], CT126)
        assert argv[0] == "ssh"
        assert "BatchMode=yes" in argv
        assert "StrictHostKeyChecking=yes" in argv
        assert "ish@192.0.2.46" in argv
        # the remote command is the final element, after the `--` sentinel
        assert argv[-2] == "--"
        assert argv[-1] == "systemctl is-active jobspy"

    def test_remote_command_tokens_are_quoted(self):
        # enum values are exact-match so this can't happen via a request,
        # but the transport must still be injection-proof on its own
        argv = executor._ssh_argv(["echo", "a b; rm -rf /"], CT126)
        assert argv[-1] == "echo 'a b; rm -rf /'"

    def test_key_and_known_hosts_paths_from_env(self, monkeypatch):
        monkeypatch.setenv("ISH_SSH_KEY", "/tmp/k")
        monkeypatch.setenv("ISH_KNOWN_HOSTS", "/tmp/kh")
        argv = executor._ssh_argv(["true"], CT126)
        assert "/tmp/k" in argv
        assert "UserKnownHostsFile=/tmp/kh" in argv

    def test_execute_with_host_invokes_ssh(self, monkeypatch):
        seen = {}

        def _fake_run(argv, **kwargs):
            seen["argv"] = argv
            raise OSError("not actually running ssh in tests")

        monkeypatch.setattr(executor.subprocess, "run", _fake_run)
        result = execute(["systemctl", "is-active", "dashboard"], 10, host=CT126)
        assert seen["argv"][0] == "ssh"
        assert result["status"] == "error"

    def test_execute_without_host_stays_local(self, monkeypatch):
        seen = {}

        def _fake_run(argv, **kwargs):
            seen["argv"] = argv
            raise OSError("stop here")

        monkeypatch.setattr(executor.subprocess, "run", _fake_run)
        execute(["echo", "hi"], 5)
        assert seen["argv"] == ["echo", "hi"]


class TestAuditSpine:
    def test_full_lifecycle_shares_one_request_id(
        self, client, fake_execute, audit_events
    ):
        resp = client.post("/execute", json=VALID_BODY, headers=AUTH)
        assert resp.status_code == 200
        names = [e["event"] for e in audit_events]
        assert names == ["request_received", "approval_decision", "execution_result"]
        rids = {e["request_id"] for e in audit_events}
        assert rids == {resp.json()["request_id"]}
        # the shared token never appears in audit fields
        assert TOKEN not in str(audit_events)

    def test_rejection_is_audited(self, client, fake_execute, audit_events):
        client.post(
            "/execute",
            json={"action": "get_service_status", "params": {"service": "sshd"}},
            headers=AUTH,
        )
        names = [e["event"] for e in audit_events]
        assert names == ["request_received", "request_rejected"]

    def test_auth_failure_is_audited(self, client, audit_events):
        client.post("/execute", json=VALID_BODY)
        names = [e["event"] for e in audit_events]
        assert names == ["request_received", "auth_rejected"]


class TestActionsEndpoint:
    """GET /actions — the tool-definition source of truth for the LLM
    orchestrator. Only auto-tier actions flagged llm_tool may appear."""

    def test_actions_needs_no_auth(self, client):
        resp = client.get("/actions")
        assert resp.status_code == 200

    def test_actions_exposes_only_llm_tools(self, client):
        actions = client.get("/actions").json()["actions"]
        names = [a["name"] for a in actions]
        assert names == [
            "get_service_logs",
            "get_service_status",
            "restart_service",
            "run_curator",
        ]
        tiers = {a["name"]: a["tier"] for a in actions}
        # v0.4: run_curator is visible but marked gated — the model may only
        # REQUEST it; /execute parks it pending human approval
        assert tiers["run_curator"] == "discord-gated"
        # v0.6: same for the restart fix action
        assert tiers["restart_service"] == "discord-gated"
        assert tiers["get_service_logs"] == "auto"

    def test_actions_schema_carries_enums_and_host(self, client):
        actions = {a["name"]: a for a in client.get("/actions").json()["actions"]}
        logs = actions["get_service_logs"]
        assert logs["host"] == "ct126"
        assert logs["params"]["unit"]["enum"] == [
            "jobspy.service",
            "jobspy-scrape.service",
            "jobspy-curator.service",
            "jobspy-curator-bebop.service",
        ]
        assert logs["description"]

    def test_llm_tool_defaults_false(self, tmp_path):
        yaml_text = """
actions:
  a1:
    description: d
    tier: auto
    params: {}
    command: "true"
    timeout: 5
"""
        f = tmp_path / "actions.yaml"
        f.write_text(yaml_text)
        reg = registry.load_registry(str(f))
        assert reg["a1"]["llm_tool"] is False

    def test_llm_tool_must_be_bool(self, tmp_path):
        yaml_text = """
actions:
  a1:
    description: d
    tier: auto
    llm_tool: "yes"
    params: {}
    command: "true"
    timeout: 5
"""
        f = tmp_path / "actions.yaml"
        f.write_text(yaml_text)
        with pytest.raises(registry.RegistryError):
            registry.load_registry(str(f))


class TestApprovalFlow:
    """v0.4 discord-gated tier: /execute parks, /approve releases or drops."""

    GATED_BODY = {
        "action": "run_curator",
        "params": {"service": "jobspy-curator.service"},
    }

    @pytest.fixture(autouse=True)
    def clean_pending(self):
        server.PENDING.clear()
        yield
        server.PENDING.clear()

    def _park(self, client):
        resp = client.post("/execute", json=self.GATED_BODY, headers=AUTH)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "pending-approval"
        return body["request_id"]

    def test_gated_action_parks_without_executing(self, client, fake_execute):
        rid = self._park(client)
        assert fake_execute == []
        assert rid in server.PENDING

    def test_approve_executes_parked_argv(self, client, fake_execute):
        rid = self._park(client)
        resp = client.post(
            "/approve",
            json={"request_id": rid, "decision": "approve", "approver": "justin"},
            headers=AUTH,
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "completed"
        assert fake_execute[0]["argv"] == [
            "systemctl", "start", "--no-block", "jobspy-curator.service"
        ]
        assert rid not in server.PENDING

    def test_deny_drops_without_executing(self, client, fake_execute):
        rid = self._park(client)
        resp = client.post(
            "/approve",
            json={"request_id": rid, "decision": "deny"},
            headers=AUTH,
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "denied"
        assert fake_execute == []
        # a denied request is gone — a second decision finds nothing
        resp = client.post(
            "/approve", json={"request_id": rid, "decision": "approve"}, headers=AUTH
        )
        assert resp.status_code == 404

    def test_unknown_request_id_404(self, client):
        resp = client.post(
            "/approve",
            json={"request_id": str(uuid.uuid4()), "decision": "approve"},
            headers=AUTH,
        )
        assert resp.status_code == 404

    def test_expired_request_is_pruned(self, client, fake_execute, monkeypatch):
        rid = self._park(client)
        # jump past the TTL — the next prune sweeps it
        server.PENDING[rid]["expires"] = 0.0
        resp = client.post(
            "/approve", json={"request_id": rid, "decision": "approve"}, headers=AUTH
        )
        assert resp.status_code == 404
        assert fake_execute == []

    def test_approve_requires_token(self, client, fake_execute):
        rid = self._park(client)
        resp = client.post(
            "/approve", json={"request_id": rid, "decision": "approve"}
        )
        assert resp.status_code == 401
        assert rid in server.PENDING  # still parked, not consumed

    def test_bad_decision_rejected(self, client):
        rid = self._park(client)
        resp = client.post(
            "/approve", json={"request_id": rid, "decision": "maybe"}, headers=AUTH
        )
        assert resp.status_code == 400


class TestRestartServiceAction:
    """v0.6: the first fix action — gated, parked, released as exact argv."""

    BODY = {"action": "restart_service", "params": {"unit": "jobspy.service"}}

    @pytest.fixture(autouse=True)
    def clean_pending(self):
        server.PENDING.clear()
        yield
        server.PENDING.clear()

    def test_parks_without_executing(self, client, fake_execute):
        resp = client.post("/execute", json=self.BODY, headers=AUTH)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "pending-approval"
        assert fake_execute == []

    def test_approve_releases_exact_restart_argv(self, client, fake_execute):
        rid = client.post("/execute", json=self.BODY, headers=AUTH).json()["request_id"]
        resp = client.post(
            "/approve",
            json={"request_id": rid, "decision": "approve", "approver": "justin"},
            headers=AUTH,
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "completed"
        assert fake_execute[0]["argv"] == ["systemctl", "restart", "jobspy.service"]
        assert fake_execute[0]["host"] == CT126

    def test_out_of_enum_unit_rejected(self, client, fake_execute):
        resp = client.post(
            "/execute",
            json={"action": "restart_service", "params": {"unit": "sshd.service"}},
            headers=AUTH,
        )
        assert resp.status_code == 400
        assert fake_execute == []


class TestApprovalTTL:
    """v0.6: 15-min default (env-tunable) with per-action approval_ttl override."""

    @pytest.fixture(autouse=True)
    def clean_pending(self):
        server.PENDING.clear()
        yield
        server.PENDING.clear()

    def test_default_ttl_is_900(self):
        # env-tunable, but the shipped default must fit a 3am alert response
        assert server.APPROVAL_TTL_SECONDS == 900.0

    def test_action_without_override_uses_default(self, client, monkeypatch):
        monkeypatch.setattr(server, "APPROVAL_TTL_SECONDS", 123.0)
        body = {"action": "run_curator", "params": {"service": "jobspy-curator.service"}}
        resp = client.post("/execute", json=body, headers=AUTH)
        assert resp.json()["expires_in"] == 123.0

    def test_per_action_ttl_overrides_default(self, client, monkeypatch):
        # restart_service pins approval_ttl: 900 — it must win over the default
        monkeypatch.setattr(server, "APPROVAL_TTL_SECONDS", 123.0)
        body = {"action": "restart_service", "params": {"unit": "jobspy.service"}}
        resp = client.post("/execute", json=body, headers=AUTH)
        assert resp.json()["expires_in"] == 900

    def test_registry_rejects_nonpositive_ttl(self, tmp_path):
        bad = tmp_path / "actions.yaml"
        bad.write_text(
            "actions:\n"
            "  a:\n"
            "    description: x\n"
            "    tier: discord-gated\n"
            "    approval_ttl: 0\n"
            "    params: {}\n"
            "    command: \"true\"\n"
            "    timeout: 5\n"
        )
        with pytest.raises(registry.RegistryError, match="approval_ttl"):
            registry.load_registry(str(bad))

    def test_registry_rejects_ttl_on_ungated_action(self, tmp_path):
        bad = tmp_path / "actions.yaml"
        bad.write_text(
            "actions:\n"
            "  a:\n"
            "    description: x\n"
            "    tier: auto\n"
            "    approval_ttl: 300\n"
            "    params: {}\n"
            "    command: \"true\"\n"
            "    timeout: 5\n"
        )
        with pytest.raises(registry.RegistryError, match="discord-gated"):
            registry.load_registry(str(bad))
