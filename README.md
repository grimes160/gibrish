# GIBRISH

A self-hosted AI ops assistant for a Proxmox homelab, built around one idea:
**the LLM is untrusted, always.** The model can read metrics, search past
incidents, and *ask* for actions — but the only path from its words to a real
command is a zero-trust execution daemon with a human-reviewed allowlist.

Two halves, one trust boundary:

- **GIBR** — the LLM side (Ollama / LiteLLM, local models on an RTX 3070).
  Reads lab state, reasons, talks on Discord. **Untrusted.**
- **ISH** — the execution side. A zero-trust daemon that is the *only* path
  from GIBR's words to real commands.

What it does today (v0.6):

- **Chat diagnostics** — @mention the Discord bot, and an agentic loop pulls
  live Prometheus/Loki state, calls read-only ISH tools mid-conversation, and
  answers with a grounded health report.
- **RAG over lab knowledge** — every diagnosis retrieves from a Chroma store
  of infrastructure docs, incident postmortems, and nightly log digests
  (CPU-only embeddings; the GPU belongs to the chat model).
- **Human-gated actions** — the model may *request* a registered action;
  a Discord admin's ✅/❌ reaction is what actually fires it.
- **Proactive alert triage** — Alertmanager fans out to GIBR, which triages
  the alert autonomously (`VERDICT: NOISE | KNOWN PATTERN | REAL`) and posts
  to Discord with any applicable fix pre-armed for one-reaction approval.

```mermaid
flowchart LR
    D(["Discord"]) <--> Bot["discord-bot\n@mention bridge\n+ :8300 /notify"]
    AM(["Alertmanager"]) -->|"POST /alert"| Tools
    Bot --> Tools["gibr-tools :8100\nagentic loop · RAG · triage"]
    Tools <-->|"tool-call loop"| LLM["LiteLLM → Ollama\nqwen3.5:9b (local GPU)"]
    Tools -->|"GET /actions · POST /execute"| ISH["ish :8200\nzero-trust executor\nactions.yaml allowlist"]
    Tools -.->|read| Mon[("Prometheus + Loki")]
    Tools -.->|retrieve| RAG[("Chroma\ndocs + log digests")]
    ISH -->|"SSH, forced-command gate"| T["target hosts"]
    ISH -.->|audit| Mon
    Bot -->|"✅/❌ admin reaction → /approve"| ISH
```

## Directory Structure

```
├── discord-bot/   # Discord front-end — the user-facing edge of GIBR
│   ├── bot.py         # discord.py client: on @mention, POST to the pipeline, reply with result
│   └── Dockerfile     # python:3.11-slim + discord.py/requests
├── gibr/          # LLM orchestration — lab data access and the agentic loop
│   ├── tools.py       # Prometheus + Loki query functions
│   ├── prompts.py     # Lab context formatter + GIBR system prompt template
│   ├── agent.py       # v0.3 agentic loop — LiteLLM tool calls against ISH
│   ├── rag.py         # v0.5 RAG — Chroma + nomic-embed (CPU) over lab docs/logs
│   ├── alerts.py      # v0.6 Alertmanager webhook → autonomous triage
│   ├── server.py      # FastAPI app — /context /diagnose /alert /rag/ingest (:8100)
│   ├── Dockerfile
│   └── requirements.txt
├── ish/           # Zero-trust execution daemon
│   ├── actions.yaml   # THE trust anchor — the only source of executable authority
│   ├── registry.py    # Loads/validates actions.yaml; resolves requests → argv
│   ├── executor.py    # subprocess runner — argv only, no shell, hard timeout;
│   │                  # SSH transport for actions with a registry host
│   ├── audit.py       # Audit events → Loki + stdout
│   ├── server.py      # FastAPI app — POST /execute, POST /approve, GET /actions (:8200)
│   ├── target/
│   │   └── ish-gate   # Forced-command gate installed on every target host
│   ├── Dockerfile     # python:3.11-slim + openssh-client
│   └── requirements.txt
└── tests/         # Test suite (pytest tests/ -v — 104 tests, no lab required)
```

## ISH — Zero-Trust Execution Daemon

ISH sits between GIBR (an untrusted LLM client) and the lab. Its core rule:
**authority derives from ISH's local `actions.yaml` only — never from the
incoming request payload.** A request may only *name* a registered action and
supply param values; everything else is decided locally.

### How a request dies or survives

1. **Schema** — body must be exactly `{action, params}`. Extra fields
   (e.g. a smuggled `command` or `tier`) → 422.
2. **Auth** — shared token in `X-ISH-Token`, constant-time compare. No
   `ISH_TOKEN` configured → fail closed (503). Bad/missing token → 401.
3. **Registry** — action must exist; param names must match the spec exactly;
   every value must be an exact enum member. Anything else → 400.
   `"dashboard; rm -rf /"` is not in the enum, so it never gets near a shell —
   and there is no shell: commands run as argv via subprocess.
4. **Tier** — `auto` executes immediately. `discord-gated` parks the request
   pending a human reaction (see Approval tiers). `typed-confirmation`
   returns 501 (not yet implemented).
5. **Execute** — argv built from the registry's command template (placeholders
   swap per-token), hard timeout from the registry. If the action declares a
   `host`, the argv runs there over SSH; otherwise it runs locally.

Every step emits an audit event to Loki and stdout, keyed by an ISH-generated
`request_id` (the audit spine). Reconstruct any request's lifecycle:

```logql
{job="ish"} | json | request_id="<id>"
```

Event types: `request_received`, `auth_rejected`, `request_rejected`,
`approval_pending`, `approval_decision`, `execution_result`.

### The action registry

`actions.yaml` ships with the registry this lab actually runs — systemd
status/log reads and a gated service start/restart on one target host. Every
addition is a reviewed diff. Key spec fields:

- **`tier`** — `auto` (read-only, immediate) / `discord-gated` (human
  reaction required) / `typed-confirmation` (reserved for destructive ops).
- **`llm_tool`** — marks an action the orchestrator may expose to the model
  as a tool. `GET /actions` returns name/description/param-enums/tier for
  `llm_tool` actions — the tool schemas the model sees come from the same
  registry that enforces them. Write actions are never `auto` for the model:
  they are exposed *request-only* — the model can ask; only a human fires.
- **`host`** — optional key into the registry's `hosts:` table
  (e.g. `ct126` → `ish@192.0.2.46`), inlined at load time. A request payload
  can no more choose a host than it can choose a command.

### SSH transport

Actions with a `host` run on that target as its dedicated `ish` user.
Both directions of the hop are locked down:

- **ISH side** — dedicated ed25519 key + pinned `known_hosts`, mounted
  read-only at `/ssh` (`BatchMode`, `IdentitiesOnly`,
  `StrictHostKeyChecking=yes`, `ConnectTimeout=5`). Remote command tokens are
  shell-quoted; the registry timeout covers the whole round trip.
- **Target side** — the key in `~ish/.ssh/authorized_keys` is
  `restrict,command="/usr/local/bin/ish-gate"`: sshd ignores the client's
  command and runs the gate (`ish/target/ish-gate`), which allowlists the
  exact command shapes the registry can produce. A compromised ISH or stolen
  key still can't run anything else — zero trust cuts both ways.

Target host setup:

```bash
useradd -m -s /bin/sh ish
install -m 755 ish/target/ish-gate /usr/local/bin/ish-gate
echo 'restrict,command="/usr/local/bin/ish-gate" ssh-ed25519 AAAA... ish@gibr' \
  > ~ish/.ssh/authorized_keys   # mkdir/chown/chmod 700/600 as usual
```

### Approval tiers

| Tier | Meaning | Status |
|---|---|---|
| `auto` | read-only, executes immediately | ✅ live |
| `discord-gated` | reversible writes, requires a Discord reaction to run | ✅ live (v0.4) |
| `typed-confirmation` | destructive, requires typed string match | 501 |

**discord-gated flow:** a validated `/execute` for a gated action does NOT
run — ISH parks it in an in-memory pending store (default TTL 900s, env
`ISH_APPROVAL_TTL`, per-action `approval_ttl` override — a 3am alert triage
needs a human-scale window; a restart still drops pending requests, which is
fail-closed) and returns `status: pending-approval` + `request_id`.
`POST /approve` (same `X-ISH-Token` auth, body
`{request_id, decision: approve|deny, approver}`) releases it — `approve`
executes the *already-validated* argv, `deny` drops it. Unknown and expired
ids both 404. Every step is audited. Downstream UX: gibr-tools appends a
deterministic `[ISH-APPROVAL:<request_id>]` marker to the bot reply; the bot
strips it, adds ✅/❌ reactions, and a **guild administrator's** reaction
drives `/approve` — approval authority is a human role check in Discord,
never the model.

### API

```bash
# Liveness (no auth)
curl http://192.0.2.60:8200/health

# Execute
curl -X POST http://192.0.2.60:8200/execute \
  -H 'Content-Type: application/json' \
  -H "X-ISH-Token: $ISH_TOKEN" \
  -d '{"action": "get_service_status", "params": {"service": "jobspy"}}'
# → {"request_id": "...", "action": "get_service_status", "tier": "auto",
#    "host": "ct126", "status": "completed", "exit_code": 0,
#    "stdout": "active", "stderr": "", "duration_ms": 264.3}
```

`exit_code != 0` with `status: "completed"` is a valid answer (`systemctl
is-active` exits nonzero for inactive units) — `status` reflects whether ISH
ran the command, not what the command found.

## gibr-tools Service

FastAPI service that gives GIBR read-only access to live lab data and runs
the agentic loop.

**Endpoints:**
- `GET /health` — liveness check
- `POST /context` — returns `{ "system_prompt": "..." }` with current
  Prometheus metrics and recent Loki errors injected
- `POST /diagnose` — body `{"content": "<user question>"}`; runs the full
  agentic loop in `agent.py`: context → LiteLLM with tool schemas fetched
  from ISH `GET /actions` → tool calls validated client-side against the
  enums *before* forwarding to ISH `/execute` (a model that invents an action
  or an out-of-enum value gets a corrective tool result, not a 400 round
  trip) → final answer. Max 3 tool rounds, then tools are stripped so the
  loop always ends. Degrades to plain no-tool diagnostics if ISH is down.
- `POST /rag/ingest` — rebuilds the knowledge store (docs wholesale, log
  digests upserted); scheduled nightly
- `POST /alert` — Alertmanager webhook receiver (see Proactive triage)

**Pre-computed verdicts:** all threshold math happens in `prompts.py` —
the context block hands the model authoritative `STATUS`/`FLAGGED`/`WATCH`
lists and forbids it from judging raw numbers, because small local models
misread numeric comparisons. Two hard-won Proxmox-LXC rules are encoded
here rather than left to the model:

- **Swap % is bucket fullness, not pressure.** LXC swap allotments fill with
  parked idle pages and read near-100% forever; a swap breach only FLAGs if
  the host's memory is also under real pressure.
- **`/proc/loadavg` in an LXC is the host's.** lxcfs doesn't virtualize it,
  so load is only evaluated for bare-metal hosts (`LOADAVG_REAL_HOSTS` env);
  container saturation uses cgroup-accurate per-CT CPU% instead.

**RAG (`rag.py`):** every `/diagnose` retrieves top-4 knowledge chunks
(cosine, distance-gated) and appends them to the system prompt as a cited
`RELEVANT LAB KNOWLEDGE` block. Store: **Chroma** on a persistent volume;
embeddings: **nomic-embed-text v1.5 via fastembed — ONNX on CPU**,
deliberately never the GPU (the chat model holds ~6.8GB of 8GB; a GPU
embedder would evict it on every question). Corpus: infrastructure docs and
incident postmortems (rebuilt wholesale nightly — the repo is the source of
truth) plus per-host daily error-log digests, which are also archived as
JSONL beyond the log store's retention. Any RAG failure degrades to the
pre-RAG prompt.

**Proactive alert triage (`alerts.py`):** Alertmanager fans out
warning/critical alerts to `POST /alert` directly (no middleware hop —
deliberately: fewer silent failure modes on an unattended 3am path; the raw
Discord receiver stays as a parallel route, so a dead triage chain degrades
to plain alerting). `/alert` acks 202 immediately (Alertmanager retries slow
webhooks — a synchronous triage would cause duplicate storms) and triages in
a background task: the same agentic loop with an alert-framed prompt that
leads with `VERDICT: NOISE | KNOWN PATTERN | REAL`. The alert text doubles
as the RAG query, so matching past incidents surface automatically. The
verdict is pushed to the bot's `/notify`; a queued fix arrives with its
approval marker, so the ✅/❌ reactions are already armed.

**The fix queueing is deterministic, not model-trusted.** Live testing
showed the local model *narrates* gated fixes ("I am requesting
restart_service") without emitting the tool call — so the same rule that
governs thresholds governs fixes: if the model's verdict is `VERDICT: REAL`
and a status tool result showed a unit inactive/failed, the orchestrator
queues the registered fix itself (`_apply_fix_policy` in `agent.py`). The
approval-marker fail-safe means a narrated-but-never-called fix simply
produces no button — the model cannot fake an approval. In-process dedup
runs one triage per `(alertname, host)` group per cooldown window.

## Discord Bot

A minimal `discord.py` client (`discord-bot/bot.py`): on an `@mention`, POST
the message to the diagnostic webhook, reply in-channel with the model's
answer. It also runs a tiny aiohttp server on `:8300` (`/notify`, docker
network only — deliberately never published) so gibr-tools can push finished
alert triages. This is load-bearing for the fix button: approval reactions
are keyed on the bot's **own** message ids, so a raw Discord webhook could
never arm them. Truncation to Discord's message limit happens *after*
approval-marker extraction — a naive cap could sever a trailing marker and
silently disarm the approval.

**Operational constraint — the 60s wall:** the bot posts to the webhook with
`timeout=60`; a round trip over 60s means silence. This is the hard limit on
model choice for the interactive path. On an RTX 3070 (ctx 16384, ~1500-token
replies, flash attention + q8_0 KV cache): `qwen3.5:9b` ~25s ✅ (default),
`qwen3.5:4b` ~17s ✅ (fast lane), `llama3.1:8b` ~20s ✅ (fallback),
`phi4:14b` ~167s ❌ (async-only).

**Hybrid-thinking caveat:** on a hard question a thinking-capable model can
spend the *entire* `max_tokens` budget on reasoning and return an empty
answer (`done_reason: length`) — which the bot drops silently. The LiteLLM
config pins `think: false` for the interactive path. Tool routing also needs
LiteLLM's `ollama_chat/` provider prefix — the legacy `ollama/` provider
breaks tool round-trips and hallucinates calls.

## Running it

This stack assumes you bring your own **Ollama** (native, GPU),
**Prometheus + Loki** (with node_exporter on your hosts), **LiteLLM**, and
**Alertmanager** — GIBRISH is the reasoning/execution layer on top, not a
monitoring distribution. See `docker-compose.example.yml` for the three
GIBRISH services and `.env.example` for configuration.

```bash
cp .env.example .env      # set ISH_TOKEN (openssl rand -hex 32) + Discord token
# one-time SSH material for ISH's remote actions:
mkdir -p ish-ssh && chmod 700 ish-ssh
ssh-keygen -t ed25519 -N "" -C "ish" -f ish-ssh/id_ed25519
ssh-keyscan -t ed25519 <target-ip> > ish-ssh/known_hosts
# ...install the pubkey on the target per "SSH transport" above, then:
docker compose -f docker-compose.example.yml up -d
curl http://localhost:8200/health
```

Edit `ish/actions.yaml` to match your hosts and units — it is deliberately
the only place executable authority lives.

## Tests

```bash
python3 -m venv .venv && .venv/bin/pip install -r tests/requirements.txt
.venv/bin/pytest tests/ -v    # 104 tests; no lab, GPU, or network required
```

## Version history

1. **v0.1** — ISH: single auto action, HTTP + shared token, Loki audit
2. **v0.2** — SSH transport + remote host targeting, forced-command gates
3. **v0.3** — agentic loop: GIBR invokes read-only ISH actions as tools
   mid-conversation
4. **v0.4** — discord-gated tier: model requests, guild-admin reaction
   approves via ISH `/approve`
5. **v0.5** — RAG over lab knowledge: repo docs + nightly log digests
   retrieved into every diagnosis
6. **v0.6** — proactive first-responder: Alertmanager → autonomous triage →
   verdict + pre-armed fix approval in Discord
7. *Next:* typed-confirmation tier for destructive actions; growing
   `actions.yaml` action-by-action, each addition a reviewed diff

## Provenance

Extracted from my private homelab monorepo (Proxmox host, ~20 LXCs, full
IaC via Terraform + Ansible, Prometheus/Loki/Grafana observability), where
it runs in production against real alerts. History starts at the v0.6
export; development continues there and is re-synced here on milestones.
