"""ISH v0.1 — zero-trust execution daemon for the GIBRISH project.

GIBR (the LLM) is an untrusted client. ISH accepts requests over HTTP with a
shared token, validates them against its local actions.yaml (the single trust
anchor), and executes only what the registry allows. Authority never derives
from the incoming request payload.

v0.1 scope: single auto-tier action (get_service_status). The discord-gated
and typed-confirmation tiers are recognized but not yet executable — requests
for them are rejected (and audited) with 501.

v0.2: actions can declare a registry-defined target host; the executor runs
them there over SSH (dedicated key, pinned known_hosts, remote forced-command
gate). get_service_status now actually reaches CT120's dashboard unit.
"""

import hmac
import os
import time
import uuid

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict

import audit
from executor import execute
from registry import ValidationError, load_registry, resolve

VERSION = "0.6.0"

# discord-gated tier: a validated request parks here until a human approves it
# (POST /approve, driven by a Discord reaction). Nothing executes while parked;
# authority still derives from the registry — approval only releases a request
# that already passed full validation. In-memory on purpose: an ISH restart
# dropping pending approvals is fail-closed, not data loss.
# v0.6: default 15 min (proactive alert triage can queue a fix at 3am — 120s
# was an interactive-only assumption); actions may override via approval_ttl.
APPROVAL_TTL_SECONDS = float(os.environ.get("ISH_APPROVAL_TTL", "900.0"))
PENDING: dict[str, dict] = {}


def _prune_pending() -> None:
    now = time.monotonic()
    for rid in [r for r, p in PENDING.items() if p["expires"] <= now]:
        pend = PENDING.pop(rid)
        audit.emit(
            "approval_decision",
            rid,
            action=pend["action"],
            decision="expired",
            reason=f"no approval within {pend['ttl']:g}s",
        )
ACTIONS_PATH = os.environ.get(
    "ISH_ACTIONS_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "actions.yaml"),
)

REGISTRY = load_registry(ACTIONS_PATH)

app = FastAPI(title="ISH", version=VERSION)


class ExecuteRequest(BaseModel):
    # extra="forbid": a request carrying fields like "command" or "tier" is
    # malformed at best, an override attempt at worst — reject it outright
    model_config = ConfigDict(extra="forbid")

    action: str
    params: dict[str, str] = {}


class ApproveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    decision: str  # "approve" | "deny" — validated in the handler for a 400
    approver: str = ""  # display name for the audit trail only, never authority


def _check_token(presented: str | None, request_id: str) -> None:
    expected = os.environ.get("ISH_TOKEN", "")
    if not expected:
        # fail closed: no configured token means no requests, not open access
        audit.emit("auth_rejected", request_id, reason="ISH_TOKEN not configured")
        raise HTTPException(status_code=503, detail="ISH_TOKEN not configured")
    if presented is None or not hmac.compare_digest(expected, presented):
        audit.emit("auth_rejected", request_id, reason="missing or invalid token")
        raise HTTPException(status_code=401, detail="invalid token")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "ish",
        "version": VERSION,
        "actions": sorted(REGISTRY),
    }


@app.get("/actions")
def actions():
    # Tool-definition source of truth for the LLM orchestrator: the schemas it
    # sees come from the same registry that enforces them. No auth — names and
    # schemas are not secrets (same trust level as /health). Only auto-tier
    # actions explicitly flagged llm_tool are exposed; the model can never see
    # (let alone pick) a gated action or one not meant for it.
    tools = []
    for name in sorted(REGISTRY):
        spec = REGISTRY[name]
        # v0.4: discord-gated actions are also exposed — the model may REQUEST
        # them, but /execute only parks them pending human approval.
        if spec["tier"] not in ("auto", "discord-gated") or not spec["llm_tool"]:
            continue
        host = spec.get("host")
        tools.append(
            {
                "name": name,
                "description": spec["description"],
                "tier": spec["tier"],
                "host": host["name"] if host else "local",
                "params": {
                    pname: {"enum": pspec["enum"]}
                    for pname, pspec in spec["params"].items()
                },
            }
        )
    return {"actions": tools}


@app.post("/execute")
def execute_action(
    req: ExecuteRequest, x_ish_token: str | None = Header(default=None)
):
    request_id = str(uuid.uuid4())
    audit.emit("request_received", request_id, action=req.action, params=req.params)

    _check_token(x_ish_token, request_id)

    try:
        argv, spec = resolve(req.action, req.params, REGISTRY)
    except ValidationError as exc:
        audit.emit(
            "request_rejected", request_id, action=req.action, reason=str(exc)
        )
        raise HTTPException(status_code=400, detail=str(exc))

    tier = spec["tier"]
    host = spec.get("host")
    host_name = host["name"] if host else "local"

    if tier == "discord-gated":
        _prune_pending()
        ttl = spec.get("approval_ttl", APPROVAL_TTL_SECONDS)
        PENDING[request_id] = {
            "action": req.action,
            "params": req.params,
            "argv": argv,
            "spec": spec,
            "host_name": host_name,
            "ttl": ttl,
            "expires": time.monotonic() + ttl,
        }
        audit.emit(
            "approval_pending",
            request_id,
            action=req.action,
            tier=tier,
            argv=argv,
            host=host_name,
            ttl=ttl,
        )
        return {
            "request_id": request_id,
            "action": req.action,
            "tier": tier,
            "host": host_name,
            "status": "pending-approval",
            "expires_in": ttl,
        }

    if tier != "auto":
        audit.emit(
            "request_rejected",
            request_id,
            action=req.action,
            tier=tier,
            reason=f"tier '{tier}' approval flow not implemented",
        )
        raise HTTPException(
            status_code=501, detail=f"tier '{tier}' not implemented"
        )

    audit.emit(
        "approval_decision",
        request_id,
        action=req.action,
        tier=tier,
        decision="auto-approved",
        argv=argv,
        host=host_name,
    )

    result = execute(argv, spec["timeout"], host=host)
    audit.emit(
        "execution_result", request_id, action=req.action, host=host_name, **result
    )

    return {
        "request_id": request_id,
        "action": req.action,
        "tier": tier,
        "host": host_name,
        **result,
    }


@app.post("/approve")
def approve_action(
    req: ApproveRequest, x_ish_token: str | None = Header(default=None)
):
    _check_token(x_ish_token, req.request_id)
    _prune_pending()

    if req.decision not in ("approve", "deny"):
        raise HTTPException(status_code=400, detail="decision must be approve|deny")

    pend = PENDING.pop(req.request_id, None)
    if pend is None:
        # unknown and expired look identical by design — nothing is revealed
        # about ids that were never issued
        raise HTTPException(status_code=404, detail="no such pending request")

    audit.emit(
        "approval_decision",
        req.request_id,
        action=pend["action"],
        decision=req.decision,
        approver=req.approver,
    )

    if req.decision == "deny":
        return {
            "request_id": req.request_id,
            "action": pend["action"],
            "host": pend["host_name"],
            "status": "denied",
        }

    result = execute(pend["argv"], pend["spec"]["timeout"], host=pend["spec"].get("host"))
    audit.emit(
        "execution_result",
        req.request_id,
        action=pend["action"],
        host=pend["host_name"],
        **result,
    )
    return {
        "request_id": req.request_id,
        "action": pend["action"],
        "tier": "discord-gated",
        "host": pend["host_name"],
        **result,
    }
