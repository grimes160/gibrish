"""Tests for the v0.6 proactive alert path (gibr-tools /alert).

Same discipline as test_agent.py: everything faked at the requests boundary.
NOTE: gibr's server.py is loaded under the module name "gibr_server" via
importlib — plain `import server` would collide with ish's server.py in
sys.modules when the whole suite runs.

Run from repo root:  pytest gibrish/tests/test_alerts.py -v
"""

import importlib.util
import os
import sys

GIBR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gibr")
sys.path.insert(0, GIBR_DIR)

import pytest
import requests
from fastapi.testclient import TestClient

import alerts


def _load_gibr_server():
    if "gibr_server" in sys.modules:
        return sys.modules["gibr_server"]
    spec = importlib.util.spec_from_file_location(
        "gibr_server", os.path.join(GIBR_DIR, "server.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["gibr_server"] = module
    spec.loader.exec_module(module)
    return module


gibr_server = _load_gibr_server()

FIRING_PAYLOAD = {
    "status": "firing",
    "groupKey": '{}:{alertname="HighMemory"}',
    "commonLabels": {"alertname": "HighMemory"},
    "alerts": [
        {
            "status": "firing",
            "labels": {
                "alertname": "HighMemory",
                "host": "netbox",
                "severity": "warning",
            },
            "annotations": {
                "summary": "Memory over 85% on netbox",
                "description": "mem_used_pct at 91% for 10m",
            },
            "startsAt": "2026-07-11T03:12:00Z",
        }
    ],
}

RESOLVED_PAYLOAD = {
    "status": "resolved",
    "alerts": [
        {
            "status": "resolved",
            "labels": {"alertname": "HighMemory", "host": "netbox"},
            "annotations": {},
        }
    ],
}


@pytest.fixture(autouse=True)
def clean_cooldowns():
    alerts._recent.clear()
    yield
    alerts._recent.clear()


@pytest.fixture
def client():
    return TestClient(gibr_server.app)


class TestFormatAlertQuery:
    def test_firing_alert_renders_all_fields(self):
        query = alerts.format_alert_query(FIRING_PAYLOAD)
        assert "HighMemory" in query
        assert "netbox" in query
        assert "severity warning" in query
        assert "Memory over 85% on netbox" in query
        assert "mem_used_pct at 91%" in query
        assert "2026-07-11T03:12:00Z" in query

    def test_resolved_only_returns_none(self):
        assert alerts.format_alert_query(RESOLVED_PAYLOAD) is None

    def test_empty_payload_returns_none(self):
        assert alerts.format_alert_query({}) is None

    def test_multi_alert_group_renders_every_firing(self):
        payload = {
            "alerts": FIRING_PAYLOAD["alerts"]
            + [
                {
                    "status": "firing",
                    "labels": {"alertname": "DiskWarning", "host": "plex"},
                    "annotations": {"summary": "disk at 82%"},
                },
                RESOLVED_PAYLOAD["alerts"][0],
            ]
        }
        query = alerts.format_alert_query(payload)
        assert "HighMemory" in query
        assert "DiskWarning" in query
        assert "plex" in query


class TestDedup:
    def test_first_group_triages(self):
        assert alerts.should_triage(alerts.dedup_key(FIRING_PAYLOAD)) is True

    def test_repeat_inside_cooldown_deduped(self):
        key = alerts.dedup_key(FIRING_PAYLOAD)
        assert alerts.should_triage(key) is True
        assert alerts.should_triage(key) is False

    def test_new_host_joining_group_retriages(self):
        assert alerts.should_triage(alerts.dedup_key(FIRING_PAYLOAD)) is True
        grown = {
            "alerts": FIRING_PAYLOAD["alerts"]
            + [
                {
                    "status": "firing",
                    "labels": {"alertname": "HighMemory", "host": "pihole"},
                }
            ]
        }
        assert alerts.should_triage(alerts.dedup_key(grown)) is True

    def test_cooldown_expiry_retriages(self, monkeypatch):
        key = alerts.dedup_key(FIRING_PAYLOAD)
        assert alerts.should_triage(key) is True
        # age the entry past the cooldown
        alerts._recent[key] -= alerts.ALERT_COOLDOWN_SECONDS + 1
        assert alerts.should_triage(key) is True


class TestAlertEndpoint:
    def test_firing_alert_accepted_and_scheduled(self, client, monkeypatch):
        ran = []
        monkeypatch.setattr(gibr_server, "run_triage", lambda p: ran.append(p))
        resp = client.post("/alert", json=FIRING_PAYLOAD)
        assert resp.status_code == 202
        assert resp.json()["status"] == "accepted"
        # TestClient runs BackgroundTasks before returning
        assert len(ran) == 1
        assert ran[0]["alerts"][0]["labels"]["alertname"] == "HighMemory"

    def test_resolved_only_ignored(self, client, monkeypatch):
        ran = []
        monkeypatch.setattr(gibr_server, "run_triage", lambda p: ran.append(p))
        resp = client.post("/alert", json=RESOLVED_PAYLOAD)
        assert resp.json()["status"] == "ignored"
        assert ran == []

    def test_repeat_deduped(self, client, monkeypatch):
        ran = []
        monkeypatch.setattr(gibr_server, "run_triage", lambda p: ran.append(p))
        client.post("/alert", json=FIRING_PAYLOAD)
        resp = client.post("/alert", json=FIRING_PAYLOAD)
        assert resp.json()["status"] == "deduped"
        assert len(ran) == 1

    def test_extra_alertmanager_fields_tolerated(self, client, monkeypatch):
        monkeypatch.setattr(gibr_server, "run_triage", lambda p: None)
        payload = {
            **FIRING_PAYLOAD,
            "receiver": "gibrish",
            "externalURL": "http://alertmanager:9093",
            "truncatedAlerts": 0,
        }
        resp = client.post("/alert", json=payload)
        assert resp.status_code == 202


class TestRunTriage:
    def test_success_posts_verdict_to_bot(self, monkeypatch):
        posted = []
        monkeypatch.setattr(
            alerts.agent,
            "triage_alert",
            lambda q: {
                "choices": [
                    {"message": {"content": "VERDICT: NOISE — parked swap"}}
                ]
            },
        )

        def fake_post(url, json=None, headers=None, timeout=None, **kw):
            posted.append({"url": url, "json": json, "headers": headers})

            class R:
                status_code = 200
                text = "ok"

            return R()

        monkeypatch.setattr(alerts.requests, "post", fake_post)
        alerts.run_triage(FIRING_PAYLOAD)
        assert len(posted) == 1
        assert posted[0]["url"] == alerts.BOT_NOTIFY_URL
        assert posted[0]["json"]["content"] == "VERDICT: NOISE — parked swap"
        assert "X-Notify-Token" in posted[0]["headers"]

    def test_triage_crash_is_swallowed(self, monkeypatch):
        def boom(q):
            raise RuntimeError("litellm exploded")

        posted = []
        monkeypatch.setattr(alerts.agent, "triage_alert", boom)
        monkeypatch.setattr(
            alerts.requests, "post", lambda *a, **k: posted.append(1)
        )
        alerts.run_triage(FIRING_PAYLOAD)  # must not raise
        assert posted == []

    def test_empty_answer_not_posted(self, monkeypatch):
        posted = []
        monkeypatch.setattr(
            alerts.agent,
            "triage_alert",
            lambda q: {"choices": [{"message": {"content": "  "}}]},
        )
        monkeypatch.setattr(
            alerts.requests, "post", lambda *a, **k: posted.append(1)
        )
        alerts.run_triage(FIRING_PAYLOAD)
        assert posted == []

    def test_bot_unreachable_is_swallowed(self, monkeypatch):
        def conn_error(*a, **k):
            raise requests.ConnectionError("bot is down")

        monkeypatch.setattr(alerts.requests, "post", conn_error)
        alerts.notify_bot("VERDICT: REAL — something")  # must not raise
