from fastapi import BackgroundTasks, FastAPI
from pydantic import BaseModel, ConfigDict

from agent import diagnose
from alerts import dedup_key, format_alert_query, run_triage, should_triage
from rag import ingest as rag_ingest
from tools import get_host_metrics, get_recent_errors
from prompts import build_system_prompt

app = FastAPI(title="GIBR Tools", version="1.2.0")


class DiagnoseRequest(BaseModel):
    content: str


class AlertWebhook(BaseModel):
    # Alertmanager sends a rich payload (groupKey, commonAnnotations, ...) —
    # accept and ignore what we don't use rather than 422 on schema drift
    model_config = ConfigDict(extra="ignore")

    status: str = ""
    alerts: list[dict] = []


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/context")
def context():
    metrics = get_host_metrics()
    errors = get_recent_errors()
    return {"system_prompt": build_system_prompt(metrics, errors)}


@app.post("/diagnose")
def diagnose_endpoint(req: DiagnoseRequest):
    # Full agentic loop (context → LLM(+ISH tools) → answer). Returns the
    # LiteLLM response shape so downstream (n8n → bot.py) parses
    # choices[0].message.content exactly as before.
    return diagnose(req.content)


@app.post("/alert", status_code=202)
def alert_endpoint(req: AlertWebhook, background: BackgroundTasks):
    # v0.6 proactive triage. Ack immediately — Alertmanager retries slow
    # webhooks, and a synchronous 30-90s triage would cause duplicate storms.
    # The triage runs in the threadpool and pushes its verdict to the bot.
    payload = req.model_dump()
    if format_alert_query(payload) is None:
        return {"status": "ignored", "reason": "no firing alerts"}
    key = dedup_key(payload)
    if not should_triage(key):
        return {"status": "deduped"}
    background.add_task(run_triage, payload)
    return {"status": "accepted"}


@app.post("/rag/ingest")
def rag_ingest_endpoint():
    # Rebuilds the doc index and upserts the last-24h log digests. Fired
    # nightly by the n8n "GIBRISH RAG Ingest" schedule; safe to run anytime
    # (idempotent). First-ever run also downloads the ONNX embed model.
    return rag_ingest()
