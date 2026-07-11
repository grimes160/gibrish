"""Proactive alert triage — GIBRISH v0.6.

Alertmanager POSTs its webhook payload straight to gibr-tools /alert (no n8n
hop — one fewer thing to break on an unattended 3am path). The endpoint acks
immediately; this module does the real work in a background task: format the
firing alerts into a triage query, run the agentic loop (RAG + ISH tools),
and push the verdict to the Discord bot's internal /notify endpoint so the
bot posts it — reaction-arming for queued fixes only works on messages the
bot itself sends.

Every failure here is logged and swallowed: the raw Alertmanager→Discord
receiver still fires for every alert (fan-out with an explicit catch-all
route), so a broken triage chain degrades to exactly the pre-v0.6 behavior.
"""

import os
import time

import requests

import agent

BOT_NOTIFY_URL = os.environ.get("BOT_NOTIFY_URL", "http://discord-bot:8300/notify")
NOTIFY_TOKEN = os.environ.get("NOTIFY_TOKEN", "")
NOTIFY_TIMEOUT = 15

# Alertmanager re-notifies on group changes (group_interval) and every
# repeat_interval while firing — each would burn a fresh GPU triage saying
# the same thing. One triage per (alertname, host) per cooldown; the raw
# Discord receiver still shows every re-notification. In-memory on purpose:
# a restart clearing the cooldowns just means one extra triage.
ALERT_COOLDOWN_SECONDS = float(os.environ.get("ALERT_COOLDOWN_SECONDS", "3600"))
_recent: dict[tuple, float] = {}


def format_alert_query(payload: dict) -> str | None:
    """Alertmanager webhook (v4) payload → triage query for the model.
    Returns None if nothing in the payload is actually firing."""
    firing = [
        a for a in payload.get("alerts", []) if a.get("status") == "firing"
    ]
    if not firing:
        return None
    lines = ["PROMETHEUS ALERT — investigate and give a triage verdict:"]
    for alert in firing:
        labels = alert.get("labels", {})
        ann = alert.get("annotations", {})
        lines.append(
            f"- {labels.get('alertname', 'unknown')} on host "
            f"{labels.get('host', 'unknown')} "
            f"(severity {labels.get('severity', 'unknown')})"
        )
        if ann.get("summary"):
            lines.append(f"  summary: {ann['summary']}")
        if ann.get("description"):
            lines.append(f"  description: {ann['description']}")
        if alert.get("startsAt"):
            lines.append(f"  firing since: {alert['startsAt']}")
    return "\n".join(lines)


def dedup_key(payload: dict) -> tuple:
    """One key per notification group: sorted (alertname, host) pairs of the
    firing alerts, so a new host joining a group re-triages but a repeat of
    the same group inside the cooldown does not."""
    return tuple(
        sorted(
            (
                a.get("labels", {}).get("alertname", ""),
                a.get("labels", {}).get("host", ""),
            )
            for a in payload.get("alerts", [])
            if a.get("status") == "firing"
        )
    )


def should_triage(key: tuple) -> bool:
    now = time.monotonic()
    for old in [k for k, ts in _recent.items() if now - ts > ALERT_COOLDOWN_SECONDS]:
        del _recent[old]
    if key in _recent:
        return False
    _recent[key] = now
    return True


def notify_bot(content: str) -> None:
    """Push the triage verdict to the bot's internal endpoint. Failures are
    logged and swallowed — the raw alert already reached Discord."""
    try:
        resp = requests.post(
            BOT_NOTIFY_URL,
            json={"content": content},
            headers={"X-Notify-Token": NOTIFY_TOKEN},
            timeout=NOTIFY_TIMEOUT,
        )
        if resp.status_code != 200:
            print(f"alerts: bot notify failed HTTP {resp.status_code}: {resp.text[:200]}")
    except requests.RequestException as exc:
        print(f"alerts: bot notify unreachable: {exc}")


def run_triage(payload: dict) -> None:
    """Background task: the whole triage, crash-proofed — an exception here
    must never take down the server worker."""
    try:
        query = format_alert_query(payload)
        if query is None:
            return
        response = agent.triage_alert(query)
        content = response["choices"][0]["message"].get("content") or ""
        if not content.strip():
            print("alerts: triage produced an empty answer — nothing posted")
            return
        notify_bot(content)
    except Exception as exc:
        print(f"alerts: triage failed: {exc}")
