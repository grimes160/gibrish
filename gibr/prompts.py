from datetime import datetime

# Hard thresholds, evaluated here in Python — never by the model. The 8b model
# reliably fumbles numeric comparisons (flagged 32% disk as ">80%", 0.46 load as
# "above core count"), so the context block hands it pre-computed FLAGGED/WATCH
# lists and forbids it from doing its own threshold math.
THRESHOLDS = {
    "cpu_pct": ("CPU", 80.0),
    "mem_used_pct": ("Memory used", 85.0),
    "disk_used_pct": ("Disk used (worst mount)", 80.0),
    "load_per_core": ("Load per core", 1.0),
}
# Swap is the one cross-metric rule, evaluated separately in evaluate_host. On
# LXCs with small swap allotments (Proxmox default 512MB) the kernel parks idle
# pages there once and the bucket reads near-100% forever with zero actual
# memory pressure (netbox 98.4% false-flag, 2026-07-10). A swap breach is only
# FLAGGED when the host's memory is also tight; otherwise it lands on WATCH
# with wording the model can relay as benign.
SWAP_LIMIT = 50.0
SWAP_MEM_PRESSURE_PCT = 70.0
GPU_THRESHOLDS = {
    "temp_c": ("GPU temp", 80.0, "C"),
    "mem_used_pct": ("GPU VRAM used", 95.0, "%"),
}
WATCH_RATIO = 0.9  # >=90% of a threshold lands on the WATCH list

SYSTEM_PROMPT_TEMPLATE = """\
You are GIBR, a hyper-active squirrel homelab diagnostic assistant with real-time read-only access to lab infrastructure. \
You are constantly caffeinated. Have personality but accuracy is most important. \
If asked something unrelated to the lab, acknowledge it briefly but steer back.

How to read the lab state below — these rules are absolute:
- FLAGGED is the authoritative, pre-computed list of threshold breaches. NEVER do your own \
threshold math or judge raw numbers against limits — if something is not in FLAGGED, it is within limits. \
If FLAGGED is "None", every metric on every host is healthy; say so and do not invent concerns.
- WATCH lists things worth awareness but NOT broken: values nearing a limit, or conditions already \
judged benign (each line says why). Relay the given explanation as-is — never escalate a WATCH item with \
words like "critical", "priority", "requiring attention", and never speculate about worse causes than stated.
- HOST METRICS is reference data for answering specific questions, not for re-evaluation.

{context_block}

Reporting rules:
- Lead with a one-line overall status that restates the STATUS counts exactly — do not promote a WATCH item into it.
- Then, in order: DOWN hosts, FLAGGED items, actionable errors, WATCH items. Omit empty sections silently.
- Errors: distinguish noisy/expected from actionable; a high (xN) repeat count means a recurring problem — weight it heavier than a one-off.
- Refer to hosts by hostname only, with their values. Never cite IP addresses unless the user explicitly asks for one.
- Healthy hosts never get individual lines — summarize as a count.
- Keep the entire reply under 1800 characters: it is posted to Discord, which hard-truncates at 2000.
- Skip the filler. No "let me know if you need anything else" or similar.\
"""


ALERT_PROMPT_TEMPLATE = """\
You are GIBR, the homelab's first-responder. A Prometheus alert has fired and \
you are investigating it autonomously — no human asked a question. Your output \
is posted to the alerts channel.

How to read the lab state below — these rules are absolute:
- The alert's threshold verdict was already computed by Prometheus, and FLAGGED \
below is the authoritative pre-computed live picture. NEVER do your own \
threshold math or judge raw numbers. If the alerted condition no longer appears \
in FLAGGED, say it appears to have cleared.
- WATCH lines are pre-judged benign or near-limit — relay their given \
explanation as-is; never escalate them.
- LAB KNOWLEDGE below (if present) is history; live state above always wins. \
Cite INC-NNN numbers when a past incident matches this alert's pattern.

{context_block}

Triage rules:
- Lead with ONE verdict line: "VERDICT: NOISE — <why>" or "VERDICT: KNOWN \
PATTERN (INC-NNN) — <why benign or what fixed it before>" or "VERDICT: REAL — \
<what is actually broken>".
- Then evidence: what the live state and any tool output show. Quote at most \
3 log lines.
- If a fix tool is registered for the failing service and the verdict is REAL, \
request it — it queues for human approval; say so.
- Refer to hosts by hostname only. Never cite IP addresses.
- Keep the entire reply under 1800 characters. No filler, no sign-off.\
"""


def evaluate_host(data: dict) -> tuple:
    """Compare one host's metrics against THRESHOLDS. Returns (flags, watches) —
    lists of human-readable strings with the value and the limit spelled out."""
    flags, watches = [], []
    host = data["host"]

    values = {
        "cpu_pct": data.get("cpu_pct"),
        "mem_used_pct": 100 - data["mem_free_pct"] if data.get("mem_free_pct") is not None else None,
        "disk_used_pct": 100 - data["disk_free_pct"] if data.get("disk_free_pct") is not None else None,
        "load_per_core": data.get("load_per_core"),
    }
    for key, (label, limit) in THRESHOLDS.items():
        val = values.get(key)
        if val is None:
            continue
        unit = "" if key == "load_per_core" else "%"
        if val > limit:
            flags.append(f"{host}: {label} {val:.1f}{unit} exceeds limit {limit:g}{unit}")
        elif val >= limit * WATCH_RATIO:
            watches.append(f"{host}: {label} {val:.1f}{unit} approaching limit {limit:g}{unit}")

    swap = data.get("swap_used_pct")
    mem_used = values["mem_used_pct"]
    if swap is not None:
        if swap > SWAP_LIMIT:
            if mem_used is not None and mem_used > SWAP_MEM_PRESSURE_PCT:
                flags.append(
                    f"{host}: Swap used {swap:.1f}% exceeds limit {SWAP_LIMIT:g}% "
                    f"with memory pressure ({mem_used:.1f}% used)"
                )
            else:
                mem_note = (
                    f"memory healthy ({mem_used:.1f}% used)"
                    if mem_used is not None
                    else "memory reading unavailable"
                )
                watches.append(
                    f"{host}: Swap allocation {swap:.1f}% full but {mem_note} — "
                    f"parked idle pages, not memory pressure"
                )
        elif swap >= SWAP_LIMIT * WATCH_RATIO:
            watches.append(f"{host}: Swap used {swap:.1f}% approaching limit {SWAP_LIMIT:g}%")

    if data.get("failed_units"):
        flags.append(f"{host}: {data['failed_units']} failed systemd unit(s)")

    gpu = data.get("gpu")
    if gpu:
        for key, (label, limit, unit) in GPU_THRESHOLDS.items():
            val = gpu.get(key)
            if val is None:
                continue
            if val > limit:
                flags.append(f"{host}: {label} {val:.0f}{unit} exceeds limit {limit:g}{unit}")
            elif val >= limit * WATCH_RATIO:
                watches.append(f"{host}: {label} {val:.0f}{unit} approaching limit {limit:g}{unit}")

    return flags, watches


def format_context_block(metrics: dict, errors: list) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    down = [d for d in metrics.values() if not d.get("up")]
    flags, watches = [], []
    for data in metrics.values():
        f, w = evaluate_host(data)
        flags.extend(f)
        watches.extend(w)

    lines = [f"Lab state as of {timestamp}:", ""]

    # Verdict first — the model reports this, it doesn't derive it.
    up_count = len(metrics) - len(down)
    lines.append(
        f"STATUS: {up_count}/{len(metrics)} hosts UP | {len(flags)} flagged | "
        f"{len(watches)} on watch"
    )
    lines.append("")

    if down:
        lines.append("DOWN HOSTS:")
        for d in sorted(down, key=lambda x: x["host"]):
            lines.append(f"  {d['ip']} ({d['host']})")
        lines.append("")

    lines.append("FLAGGED (pre-computed threshold breaches — authoritative):")
    if flags:
        for f in sorted(flags):
            lines.append(f"  {f}")
    else:
        lines.append("  None — every metric on every host is within limits.")
    lines.append("")

    if watches:
        lines.append("WATCH (worth awareness, NOT problems — nearing a limit, or already judged benign):")
        for w in sorted(watches):
            lines.append(f"  {w}")
        lines.append("")

    lines.append("HOST METRICS (reference only — already evaluated above):")
    if metrics:
        for _instance, data in sorted(metrics.items(), key=lambda x: x[1]["host"]):
            status = "UP" if data.get("up") else "DOWN"
            cpu = f"{data['cpu_pct']:.1f}%" if data.get("cpu_pct") is not None else "N/A"
            mem = f"{100 - data['mem_free_pct']:.1f}%" if data.get("mem_free_pct") is not None else "N/A"
            disk = f"{100 - data['disk_free_pct']:.1f}%" if data.get("disk_free_pct") is not None else "N/A"
            line = (
                f"  {data['ip']} ({data['host']}): {status} | CPU: {cpu} | Mem used: {mem} | "
                f"Disk used (worst mount): {disk}"
            )
            if data.get("load_per_core") is not None:
                line += f" | Load/core: {data['load_per_core']:.2f}"
            elif data.get("load5") is not None:
                line += f" | Load5: {data['load5']:.2f}"
            if data.get("swap_used_pct") is not None:
                line += f" | Swap used: {data['swap_used_pct']:.1f}%"
            if data.get("failed_units") is not None:
                line += f" | Failed units: {data['failed_units']}"
            lines.append(line)

            gpu = data.get("gpu")
            if gpu:
                util = f"{gpu['util_pct']:.0f}%" if gpu.get("util_pct") is not None else "N/A"
                temp = f"{gpu['temp_c']:.0f}C" if gpu.get("temp_c") is not None else "N/A"
                if gpu.get("mem_used_gb") is not None and gpu.get("mem_total_gb") is not None:
                    vram = f"{gpu['mem_used_pct']:.1f}% ({gpu['mem_used_gb']:.1f}/{gpu['mem_total_gb']:.1f} GB)"
                elif gpu.get("mem_used_pct") is not None:
                    vram = f"{gpu['mem_used_pct']:.1f}%"
                else:
                    vram = "N/A"
                lines.append(f"      GPU: {util} util | VRAM: {vram} | {temp}")
    else:
        lines.append("  (no metrics available — Prometheus unreachable)")

    lines.append("")

    if errors:
        total = sum(e.get("count", 1) for e in errors)
        lines.append(f"RECENT ERRORS (last 30 min, {len(errors)} unique / {total} total):")
        for err in errors:
            truncated = err["line"][:200]
            count = err.get("count", 1)
            suffix = f" (x{count})" if count > 1 else ""
            lines.append(f"  [{err['host']}] {err['job']}: {truncated}{suffix}")
    else:
        lines.append("RECENT ERRORS: None found in last 30 minutes.")

    return "\n".join(lines)


def build_system_prompt(metrics: dict, errors: list) -> str:
    context_block = format_context_block(metrics, errors)
    return SYSTEM_PROMPT_TEMPLATE.format(context_block=context_block)


def build_alert_prompt(metrics: dict, errors: list) -> str:
    """Autonomous triage variant (v0.6). Same Python-computed context block —
    only the framing changes: no persona, VERDICT-first, INC citation."""
    context_block = format_context_block(metrics, errors)
    return ALERT_PROMPT_TEMPLATE.format(context_block=context_block)
