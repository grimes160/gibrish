"""Tests for the v0.3 agentic diagnostic loop (gibr-tools /diagnose).

Everything is mocked at the requests boundary — no LiteLLM, ISH, Prometheus,
or Loki is ever contacted. The scripted FakeLLM returns queued responses so
each test controls exactly what the "model" does per round.

Run from repo root:  pytest gibrish/tests/test_agent.py -v
"""

import json
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gibr")
)

import pytest
import requests

import agent

SPECS = [
    {
        "name": "get_service_status",
        "description": "Check a unit",
        "host": "ct126",
        "params": {"service": {"enum": ["jobspy", "jobspy-scrape.timer"]}},
    }
]

TOOL_CALL_MSG = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "get_service_status",
                "arguments": '{"service": "jobspy-scrape.timer"}',
            },
        }
    ],
}


def llm_response(message):
    return {"choices": [{"message": message, "finish_reason": "stop"}]}


class FakeResp:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


@pytest.fixture(autouse=True)
def no_lab_calls(monkeypatch):
    """Stub the context builders so no Prometheus/Loki traffic happens."""
    monkeypatch.setattr(agent, "get_host_metrics", lambda: {})
    monkeypatch.setattr(agent, "get_recent_errors", lambda: [])
    monkeypatch.setattr(agent, "build_system_prompt", lambda m, e: "LAB STATE")
    monkeypatch.setattr(agent, "build_alert_prompt", lambda m, e: "ALERT LAB STATE")


@pytest.fixture
def wire(monkeypatch):
    """Fake the whole HTTP boundary. Queue LLM responses via wire.llm_queue;
    every outbound call is recorded for assertions."""

    class Wire:
        def __init__(self):
            self.llm_queue = []
            self.llm_requests = []
            self.llm_timeouts = []
            self.ish_executes = []
            self.specs = SPECS

    w = Wire()

    def fake_get(url, timeout=None, **kw):
        assert url.endswith("/actions")
        return FakeResp({"actions": w.specs})

    def fake_post(url, json=None, headers=None, timeout=None, **kw):
        if url.endswith("/chat/completions"):
            w.llm_requests.append(json)
            w.llm_timeouts.append(timeout)
            return FakeResp(w.llm_queue.pop(0))
        if url.endswith("/execute"):
            w.ish_executes.append({"body": json, "headers": headers})
            return FakeResp(
                {
                    "status": "completed",
                    "exit_code": 0,
                    "stdout": "active",
                    "stderr": "",
                }
            )
        raise AssertionError(f"unexpected POST {url}")

    monkeypatch.setattr(agent.requests, "get", fake_get)
    monkeypatch.setattr(agent.requests, "post", fake_post)
    return w


class TestToolSchemas:
    def test_to_openai_tools_shape(self):
        tools = agent.to_openai_tools(SPECS)
        fn = tools[0]["function"]
        assert tools[0]["type"] == "function"
        assert fn["name"] == "get_service_status"
        assert fn["parameters"]["properties"]["service"]["enum"] == [
            "jobspy",
            "jobspy-scrape.timer",
        ]
        assert fn["parameters"]["required"] == ["service"]


class TestValidateToolCall:
    def test_unknown_tool(self):
        err = agent.validate_tool_call("rm_rf", {"service": "jobspy"}, SPECS)
        assert "unknown tool" in err

    def test_param_name_mismatch(self):
        err = agent.validate_tool_call("get_service_status", {"unit": "jobspy"}, SPECS)
        assert "param mismatch" in err

    def test_out_of_enum_value(self):
        err = agent.validate_tool_call(
            "get_service_status", {"service": "sshd"}, SPECS
        )
        assert "not allowed" in err

    def test_clean_call(self):
        assert (
            agent.validate_tool_call(
                "get_service_status", {"service": "jobspy"}, SPECS
            )
            is None
        )


class TestDiagnoseLoop:
    def test_plain_answer_passthrough(self, wire):
        final = llm_response({"role": "assistant", "content": "all healthy"})
        wire.llm_queue.append(final)
        assert agent.diagnose("status?") == final
        # tools were offered on the (only) call
        assert "tools" in wire.llm_requests[0]

    def test_tool_round_trip(self, wire):
        wire.llm_queue.append(llm_response(TOOL_CALL_MSG))
        final = llm_response({"role": "assistant", "content": "timer is active"})
        wire.llm_queue.append(final)

        assert agent.diagnose("is the scrape timer up?") == final

        # ISH got exactly one properly-authed, registry-shaped request
        assert len(wire.ish_executes) == 1
        ex = wire.ish_executes[0]
        assert ex["body"] == {
            "action": "get_service_status",
            "params": {"service": "jobspy-scrape.timer"},
        }
        assert ex["headers"]["X-ISH-Token"] == agent.ISH_TOKEN

        # second LLM call carried the tool result message
        tool_msgs = [
            m for m in wire.llm_requests[1]["messages"] if m.get("role") == "tool"
        ]
        assert len(tool_msgs) == 1
        assert "active" in tool_msgs[0]["content"]

    def test_out_of_enum_arg_never_reaches_ish(self, wire):
        bad_call = json.loads(json.dumps(TOOL_CALL_MSG))
        bad_call["tool_calls"][0]["function"]["arguments"] = '{"service": "sshd"}'
        wire.llm_queue.append(llm_response(bad_call))
        final = llm_response({"role": "assistant", "content": "cannot check that"})
        wire.llm_queue.append(final)

        assert agent.diagnose("check sshd") == final
        assert wire.ish_executes == []
        tool_msgs = [
            m for m in wire.llm_requests[1]["messages"] if m.get("role") == "tool"
        ]
        assert tool_msgs[0]["content"].startswith("tool error:")

    def test_loop_caps_and_final_round_drops_tools(self, wire):
        # model stubbornly tool-calls every round
        for _ in range(agent.MAX_TOOL_ROUNDS):
            wire.llm_queue.append(llm_response(json.loads(json.dumps(TOOL_CALL_MSG))))
        final = llm_response({"role": "assistant", "content": "best effort answer"})
        wire.llm_queue.append(final)

        assert agent.diagnose("loop forever") == final
        assert len(wire.llm_requests) == agent.MAX_TOOL_ROUNDS + 1
        # every round but the last offered tools; the last must not
        assert all("tools" in r for r in wire.llm_requests[:-1])
        assert "tools" not in wire.llm_requests[-1]

    def test_ish_down_degrades_to_plain_diagnostics(self, wire, monkeypatch):
        def broken_get(url, timeout=None, **kw):
            raise requests.ConnectionError("ish is down")

        monkeypatch.setattr(agent.requests, "get", broken_get)
        final = llm_response({"role": "assistant", "content": "context-only answer"})
        wire.llm_queue.append(final)

        assert agent.diagnose("status?") == final
        assert "tools" not in wire.llm_requests[0]
        assert wire.ish_executes == []


class TestPendingApproval:
    """v0.4: gated tool call → parked at ISH → deterministic marker appended."""

    def test_gated_call_appends_marker(self, wire, monkeypatch):
        gated_spec = {
            "name": "run_curator",
            "description": "Request a curator run",
            "tier": "discord-gated",
            "host": "ct126",
            "params": {"service": {"enum": ["jobspy-curator.service"]}},
        }
        wire.specs = SPECS + [gated_spec]

        call = json.loads(json.dumps(TOOL_CALL_MSG))
        call["tool_calls"][0]["function"]["name"] = "run_curator"
        call["tool_calls"][0]["function"]["arguments"] = (
            '{"service": "jobspy-curator.service"}'
        )
        wire.llm_queue.append(llm_response(call))
        wire.llm_queue.append(
            llm_response({"role": "assistant", "content": "queued — approve it"})
        )

        def pending_post(url, json=None, headers=None, timeout=None, **kw):
            if url.endswith("/chat/completions"):
                wire.llm_requests.append(json)
                return FakeResp(wire.llm_queue.pop(0))
            if url.endswith("/execute"):
                wire.ish_executes.append({"body": json, "headers": headers})
                return FakeResp(
                    {
                        "request_id": "abc-123",
                        "status": "pending-approval",
                        "expires_in": 120.0,
                    }
                )
            raise AssertionError(f"unexpected POST {url}")

        monkeypatch.setattr(agent.requests, "post", pending_post)

        response = agent.diagnose("run the curator")
        content = response["choices"][0]["message"]["content"]
        assert "[ISH-APPROVAL:abc-123]" in content
        assert "queued — approve it" in content

    def test_gated_description_marks_approval(self):
        gated = {
            "name": "run_curator",
            "description": "Request a curator run",
            "tier": "discord-gated",
            "host": "ct126",
            "params": {},
        }
        tools = agent.to_openai_tools([gated])
        assert "requires human approval" in tools[0]["function"]["description"]


class TestTriageAlert:
    """v0.6: autonomous alert triage — same loop, alert framing, no 60s wall."""

    def test_uses_alert_prompt_and_rules(self, wire):
        wire.llm_queue.append(
            llm_response({"role": "assistant", "content": "VERDICT: NOISE — test"})
        )
        agent.triage_alert("PROMETHEUS ALERT — HighMemory on netbox")
        system = wire.llm_requests[0]["messages"][0]["content"]
        assert system.startswith("ALERT LAB STATE")
        # alert rules, not the interactive ones keyed on "the user asks"
        assert "MANDATORY FIX STEP" in system
        assert "ONLY when the user asks" not in system

    def test_uses_alert_timeout(self, wire):
        wire.llm_queue.append(llm_response({"role": "assistant", "content": "ok"}))
        agent.triage_alert("some alert")
        assert wire.llm_timeouts == [agent.LLM_TIMEOUT_ALERT]

    def test_diagnose_keeps_interactive_timeout(self, wire):
        wire.llm_queue.append(llm_response({"role": "assistant", "content": "ok"}))
        agent.diagnose("status?")
        assert wire.llm_timeouts == [agent.LLM_TIMEOUT]

    def test_gated_fix_appends_marker_in_triage(self, wire, monkeypatch):
        fix_spec = {
            "name": "restart_service",
            "description": "Restart a unit",
            "tier": "discord-gated",
            "host": "ct126",
            "params": {"unit": {"enum": ["jobspy.service"]}},
        }
        wire.specs = SPECS + [fix_spec]

        call = json.loads(json.dumps(TOOL_CALL_MSG))
        call["tool_calls"][0]["function"]["name"] = "restart_service"
        call["tool_calls"][0]["function"]["arguments"] = '{"unit": "jobspy.service"}'
        wire.llm_queue.append(llm_response(call))
        wire.llm_queue.append(
            llm_response(
                {"role": "assistant", "content": "VERDICT: REAL — restart queued"}
            )
        )

        def pending_post(url, json=None, headers=None, timeout=None, **kw):
            if url.endswith("/chat/completions"):
                wire.llm_requests.append(json)
                wire.llm_timeouts.append(timeout)
                return FakeResp(wire.llm_queue.pop(0))
            if url.endswith("/execute"):
                wire.ish_executes.append({"body": json, "headers": headers})
                return FakeResp(
                    {
                        "request_id": "fix-789",
                        "status": "pending-approval",
                        "expires_in": 900.0,
                    }
                )
            raise AssertionError(f"unexpected POST {url}")

        monkeypatch.setattr(agent.requests, "post", pending_post)

        response = agent.triage_alert("jobspy.service failed on CT126")
        content = response["choices"][0]["message"]["content"]
        assert "[ISH-APPROVAL:fix-789]" in content
        assert "VERDICT: REAL" in content


class TestFixPolicy:
    """v0.6: deterministic fix queueing — the model judges (VERDICT: REAL),
    Python queues the registered fix. Born from live testing: qwen3.5 calls
    read tools but narrates the gated fix instead of calling it."""

    FIX_SPEC = {
        "name": "restart_service",
        "description": "Restart a unit",
        "tier": "discord-gated",
        "host": "ct126",
        "params": {"unit": {"enum": ["jobspy.service", "jobspy-scrape.service"]}},
    }

    def _wire_down_status(self, wire, monkeypatch, verdict):
        """Model checks jobspy's status (comes back inactive), then answers
        with the given verdict and NO fix call."""
        wire.specs = SPECS + [self.FIX_SPEC]
        status_call = json.loads(json.dumps(TOOL_CALL_MSG))
        status_call["tool_calls"][0]["function"]["arguments"] = '{"service": "jobspy"}'
        wire.llm_queue.append(llm_response(status_call))
        wire.llm_queue.append(llm_response({"role": "assistant", "content": verdict}))

        def post(url, json=None, headers=None, timeout=None, **kw):
            if url.endswith("/chat/completions"):
                wire.llm_requests.append(json)
                wire.llm_timeouts.append(timeout)
                return FakeResp(wire.llm_queue.pop(0))
            if url.endswith("/execute"):
                wire.ish_executes.append({"body": json, "headers": headers})
                if json["action"] == "restart_service":
                    return FakeResp(
                        {
                            "request_id": "policy-42",
                            "status": "pending-approval",
                            "expires_in": 900.0,
                        }
                    )
                return FakeResp(
                    {
                        "status": "completed",
                        "exit_code": 3,
                        "stdout": "inactive",
                        "stderr": "",
                    }
                )
            raise AssertionError(f"unexpected POST {url}")

        monkeypatch.setattr(agent.requests, "post", post)

    def test_real_verdict_and_down_unit_queues_fix(self, wire, monkeypatch):
        self._wire_down_status(
            wire, monkeypatch, "VERDICT: REAL — jobspy.service is down"
        )
        response = agent.triage_alert("jobspy.service reported down")
        content = response["choices"][0]["message"]["content"]
        assert "[ISH-APPROVAL:policy-42]" in content
        assert "Fix queued for approval" in content
        fix_calls = [
            e for e in wire.ish_executes if e["body"]["action"] == "restart_service"
        ]
        # short name "jobspy" observed down → full unit queued, exactly once
        assert [e["body"]["params"] for e in fix_calls] == [
            {"unit": "jobspy.service"}
        ]

    def test_noise_verdict_never_queues(self, wire, monkeypatch):
        self._wire_down_status(wire, monkeypatch, "VERDICT: NOISE — expected")
        agent.triage_alert("some alert")
        assert not any(
            e["body"]["action"] == "restart_service" for e in wire.ish_executes
        )

    def test_interactive_diagnose_never_applies_policy(self, wire, monkeypatch):
        self._wire_down_status(
            wire, monkeypatch, "VERDICT: REAL — but this is /diagnose"
        )
        agent.diagnose("is the scrape timer up?")
        assert not any(
            e["body"]["action"] == "restart_service" for e in wire.ish_executes
        )

    def test_short_name_maps_to_full_unit(self):
        specs = [self.FIX_SPEC]
        assert agent._fix_unit_for("jobspy", specs) == "jobspy.service"
        assert agent._fix_unit_for("jobspy.service", specs) == "jobspy.service"
        assert agent._fix_unit_for("jobspy-scrape.timer", specs) is None
        assert agent._fix_unit_for("jobspy", []) is None
