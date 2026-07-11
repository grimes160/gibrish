"""Audit pipeline — every request, decision, and result ships to Loki.

The request_id is the audit spine: every event for a request carries it, so a
request's full lifecycle is reconstructable with one LogQL query:

    {job="ish"} | json | request_id="<id>"

Events also print to stdout (docker logs), so an unreachable Loki never loses
the trail entirely. Shipping is best-effort with a short timeout — the audit
path must never block or fail the request path.
"""

import json
import os
import time
from datetime import datetime, timezone

import requests

LOKI_URL = os.environ.get("ISH_LOKI_URL", "http://loki:3100")
_PUSH_TIMEOUT = 2


def emit(event: str, request_id: str, **fields) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "request_id": request_id,
        **fields,
    }
    line = json.dumps(record, default=str)
    print(line, flush=True)
    _ship(event, line)


def _ship(event: str, line: str) -> None:
    # request_id stays in the log line, not the labels — unbounded label
    # values would blow up Loki's index
    payload = {
        "streams": [
            {
                "stream": {"job": "ish", "service": "ish", "event": event},
                "values": [[str(time.time_ns()), line]],
            }
        ]
    }
    try:
        requests.post(
            f"{LOKI_URL}/loki/api/v1/push", json=payload, timeout=_PUSH_TIMEOUT
        )
    except requests.RequestException:
        pass
