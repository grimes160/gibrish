"""Agentic diagnostic loop — GIBRISH v0.3.

Lets the model invoke ISH's read-only diagnostic actions as tools while
answering. The trust boundary is unchanged: ISH validates every request
against its own actions.yaml regardless of what happens here. This module
adds a second, client-side line of defense — tool args are checked against
the enums fetched from ISH *before* anything is forwarded, so a model that
invents an action or an out-of-enum value (observed with qwen3.5:4b) gets a
corrective tool result instead of a 400 round trip.

Loop shape: context → LLM(+tools) → (tool call → ISH → result)* → answer.
MAX_TOOL_ROUNDS caps runaway loops; the final round strips tools so the
model must answer with what it has.
"""

import json
import os

import requests

from prompts import build_alert_prompt, build_system_prompt
from rag import knowledge_block
from tools import get_host_metrics, get_recent_errors

LITELLM_URL = os.environ.get("LITELLM_URL", "http://litellm:4000")
ISH_URL = os.environ.get("ISH_URL", "http://ish:8200")
ISH_TOKEN = os.environ.get("ISH_TOKEN", "")

# ollama_chat provider is load-bearing for tool calls (see litellm-config.yaml);
# 9b only — 4b emits out-of-enum args.
MODEL = "ollama/qwen3.5:9b"
MAX_TOKENS = 1500
TEMPERATURE = 0.3
MAX_TOOL_ROUNDS = 3
LLM_TIMEOUT = 40  # per call; whole loop must stay inside the bot's 60s wall
LLM_TIMEOUT_ALERT = 90  # alert triage has no human waiting — headroom, not haste
ISH_TIMEOUT = 20
TOOL_OUTPUT_MAX_CHARS = 1500

TOOL_RULES = """

Tool rules:
- Call a tool ONLY when the user asks about a specific service, or a FLAGGED/error \
item needs live status or logs to explain. Questions the lab state above already \
answers need NO tool call.
- Tools cover only the jobspy units on CT126. For anything else, answer from the \
lab state and say live inspection isn't wired up for that host yet.
- Tools marked "requires human approval" do NOT run when called — they are queued, \
and the human approves via a Discord reaction. Call one only when the user asks for \
that action; then tell them it awaits their approval.
- After a tool result arrives, answer — do not repeat the same call."""

# Autonomous-triage variant: the interactive rules key off "the user asks",
# which is meaningless when a Prometheus alert is the caller. Wording is
# deliberately blunt about narration: on the first live fix-button test
# qwen3.5 wrote "Requesting a human approval for restart_service" as prose
# without emitting the tool call — text claims must be declared worthless.
ALERT_TOOL_RULES = """

Tool rules:
- Actions happen ONLY through tool calls. Text like "I checked the status" or \
"requesting approval for a restart" does NOTHING unless you actually emitted \
the tool call — never write such claims without the call.
- If the alert concerns a jobspy unit on CT126, CALL get_service_status \
before giving a verdict. For any other host, triage from the lab state alone \
and say live inspection isn't wired up for that host.
- MANDATORY FIX STEP: when a tool result shows a unit inactive or failed and \
restart_service covers that unit, your next response MUST be the \
restart_service tool call — not a verdict, not a recommendation. Writing \
"needs restart_service" without calling it is a failure. The call does not \
run anything; it queues the restart for a human's Discord reaction, and the \
approval buttons appear automatically after your call.
- Only after the restart_service result returns do you write the final \
verdict, mentioning the fix is queued for approval.
- Do not repeat a call you already made."""

# Deterministic marker the Discord bot keys on to wire up approval reactions.
# The agent appends it — never the model — so approval plumbing can't be
# hallucinated or forgotten.
APPROVAL_MARKER = "[ISH-APPROVAL:{request_id}]"


def fetch_tool_specs() -> list:
    """ISH's /actions is the tool-definition source of truth — the schemas the
    model sees come from the same registry that enforces them."""
    resp = requests.get(f"{ISH_URL}/actions", timeout=5)
    resp.raise_for_status()
    return resp.json()["actions"]


def to_openai_tools(specs: list) -> list:
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"]
                + (
                    " (requires human approval — the call queues the action;"
                    " it does not run until a human approves)"
                    if spec.get("tier") == "discord-gated"
                    else ""
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        pname: {"type": "string", "enum": pspec["enum"]}
                        for pname, pspec in spec["params"].items()
                    },
                    "required": sorted(spec["params"]),
                },
            },
        }
        for spec in specs
    ]


def validate_tool_call(name: str, args: dict, specs: list) -> str | None:
    """Client-side pre-check mirroring ISH's registry rules. Returns an error
    string for the model, or None if the call is clean."""
    spec = next((s for s in specs if s["name"] == name), None)
    if spec is None:
        return f"unknown tool '{name}' — available: {sorted(s['name'] for s in specs)}"
    expected = set(spec["params"])
    if set(args) != expected:
        return f"param mismatch: expected {sorted(expected)}, got {sorted(args)}"
    for pname, value in args.items():
        enum = spec["params"][pname]["enum"]
        if value not in enum:
            return f"param '{pname}': '{value}' not allowed — choose from {enum}"
    return None


def call_ish(name: str, args: dict) -> tuple[str, str | None]:
    """Execute a validated action via ISH. Returns (rendered result for the
    model, pending request_id if the action queued for human approval)."""
    try:
        resp = requests.post(
            f"{ISH_URL}/execute",
            json={"action": name, "params": args},
            headers={"X-ISH-Token": ISH_TOKEN},
            timeout=ISH_TIMEOUT,
        )
    except requests.RequestException as exc:
        return f"ISH unreachable: {exc}", None
    if resp.status_code != 200:
        return (
            f"ISH rejected the request (HTTP {resp.status_code}): {resp.text[:300]}",
            None,
        )
    result = resp.json()
    if result.get("status") == "pending-approval":
        rid = result["request_id"]
        return (
            f"action '{name}' is QUEUED awaiting human approval "
            f"(expires in {result.get('expires_in', 0):.0f}s). Tell the user to "
            "approve or deny it with the reaction on this message.",
            rid,
        )
    out = result.get("stdout") or ""
    err = result.get("stderr") or ""
    rendered = (
        f"status={result.get('status')} exit_code={result.get('exit_code')}\n"
        f"stdout:\n{out}" + (f"\nstderr:\n{err}" if err else "")
    )
    return rendered[:TOOL_OUTPUT_MAX_CHARS], None


def _chat(messages: list, tools: list | None, timeout: float = LLM_TIMEOUT) -> dict:
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
    }
    if tools:
        payload["tools"] = tools
    resp = requests.post(
        f"{LITELLM_URL}/v1/chat/completions", json=payload, timeout=timeout
    )
    resp.raise_for_status()
    return resp.json()


# Deterministic fix policy for the alert path (v0.6). Live finding across
# three tests: qwen3.5:9b reliably CALLS read tools but narrates the gated
# fix ("I am requesting restart_service") without emitting the call — no
# amount of prompt escalation fixed it. So the same rule that governs
# thresholds governs fixes: the model judges (VERDICT), Python acts. If the
# verdict is REAL and a status tool result showed a unit down, the
# orchestrator queues the registered fix itself. The human reaction remains
# the only thing that executes anything.
FIX_ACTION = "restart_service"
DOWN_STATES = ("inactive", "failed")


def _fix_unit_for(observed: str, specs: list) -> str | None:
    """Map an observed get_service_status arg to the fix action's enum
    (status accepts short names like 'jobspy'; restart wants the full unit).
    None = the fix action doesn't cover it (timers stay uncovered on purpose)."""
    spec = next((s for s in specs if s["name"] == FIX_ACTION), None)
    if spec is None or "unit" not in spec.get("params", {}):
        return None
    enum = spec["params"]["unit"]["enum"]
    if observed in enum:
        return observed
    if f"{observed}.service" in enum:
        return f"{observed}.service"
    return None


def _apply_fix_policy(
    response: dict, down_units: list, specs: list, pending_ids: list
) -> None:
    """Queue the registered fix for units a status tool observed down — only
    when the model's own verdict is REAL and it didn't already queue one."""
    content = response["choices"][0]["message"].get("content") or ""
    if pending_ids or "VERDICT: REAL" not in content:
        return
    queued = []
    for observed in dict.fromkeys(down_units):  # de-dupe, keep order
        unit = _fix_unit_for(observed, specs)
        if unit is None or unit in queued:
            continue
        result, pending_id = call_ish(FIX_ACTION, {"unit": unit})
        if pending_id:
            pending_ids.append(pending_id)
            queued.append(unit)
    if queued:
        response["choices"][0]["message"]["content"] = content + (
            "\n\nFix queued for approval: restart of "
            + ", ".join(f"`{u}`" for u in queued)
            + " — approve or deny with the reactions below."
        )


def _run_loop(
    user_content: str,
    system_prompt_builder,
    tool_rules: str,
    llm_timeout: float,
    fix_policy: bool = False,
) -> dict:
    """The agentic loop, shared by the interactive and alert-triage paths.
    Returns the final LiteLLM response verbatim so callers keep the
    choices[0].message.content contract."""
    system_prompt = system_prompt_builder(get_host_metrics(), get_recent_errors())

    # RAG (v0.5): top-k lab knowledge for THIS question, appended after the
    # live state. Degrades to nothing if the store is empty or rag is broken.
    kb = knowledge_block(user_content)
    if kb:
        system_prompt += "\n\n" + kb

    try:
        specs = fetch_tool_specs()
    except requests.RequestException:
        specs = []  # ISH down → degrade gracefully to plain diagnostics

    tools = to_openai_tools(specs) if specs else None
    if tools:
        system_prompt += tool_rules

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    response = _chat(messages, tools, timeout=llm_timeout)
    rounds = 0
    pending_ids: list[str] = []
    down_units: list[str] = []  # get_service_status args observed down
    while tools and rounds < MAX_TOOL_ROUNDS:
        message = response["choices"][0]["message"]
        tool_calls = message.get("tool_calls")
        if not tool_calls:
            break
        rounds += 1
        messages.append(message)
        for call in tool_calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args, error = {}, "arguments were not valid JSON"
            else:
                error = validate_tool_call(name, args, specs)
            if error:
                content = f"tool error: {error}"
            else:
                content, pending_id = call_ish(name, args)
                if pending_id:
                    pending_ids.append(pending_id)
                if name == "get_service_status" and any(
                    state in content for state in DOWN_STATES
                ):
                    down_units.append(args.get("service", ""))
            messages.append(
                {"role": "tool", "tool_call_id": call.get("id", name), "content": content}
            )
        # last permitted round answers without tools so the loop always ends
        response = _chat(
            messages,
            tools if rounds < MAX_TOOL_ROUNDS else None,
            timeout=llm_timeout,
        )

    if fix_policy and down_units:
        _apply_fix_policy(response, down_units, specs, pending_ids)

    # append machine-readable approval markers for the Discord bot — done
    # here deterministically, never left to the model
    if pending_ids:
        message = response["choices"][0]["message"]
        markers = " ".join(APPROVAL_MARKER.format(request_id=r) for r in pending_ids)
        message["content"] = (message.get("content") or "") + "\n" + markers

    return response


def diagnose(user_content: str) -> dict:
    """Interactive path (Discord @mention). Must stay inside the bot's 60s wall."""
    return _run_loop(user_content, build_system_prompt, TOOL_RULES, LLM_TIMEOUT)


def triage_alert(alert_text: str) -> dict:
    """Autonomous path (v0.6): a fired Prometheus alert is the 'user'. The
    alert text (alertname + host + summary) doubles as the RAG query, so past
    INC-NNN chunks matching this alert's pattern surface automatically."""
    return _run_loop(
        alert_text,
        build_alert_prompt,
        ALERT_TOOL_RULES,
        LLM_TIMEOUT_ALERT,
        fix_policy=True,
    )
