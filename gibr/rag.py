"""RAG for GIBRISH — retrieval over curated lab knowledge (v0.5).

Design (docs/rag-gibrish-scoping.md): Chroma persisted under RAG_DATA (a
compose volume — it must survive container recreation) + nomic-embed-text
v1.5 via fastembed, ONNX on CPU. CPU embedding is load-bearing: qwen3.5:9b
holds ~6.8GB of the 8GB card, and a GPU embedder would evict it on every
query. A warm query embed is tens of ms; retrieval adds <500ms to a 5-7s
round trip.

Two chunk kinds share one collection:
- kind=doc  — repo docs (LABSTATE per section, TROUBLESHOOTING per INC,
  READMEs, docs/*.md). Rebuilt wholesale on every ingest; the repo is the
  source of truth, the index is disposable.
- kind=log  — per-host daily error digests + ISH audit digests from Loki
  (phase 2). Upserted by deterministic id, so re-runs are idempotent, and
  archived as JSONL under RAG_DATA/log-archive/ — that archive outlives
  Loki's retention window.

chromadb/fastembed imports live inside functions: the test suite exercises
the pure chunking/formatting logic without the heavy deps installed.
"""

import json
import os
import re
import time

import requests

RAG_DATA = os.environ.get("RAG_DATA", "/data")
REPO_PATH = os.environ.get("REPO_PATH", "/repo")
LOKI_URL = os.environ.get("LOKI_URL", "http://loki:3100")

EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"
COLLECTION = "lab-knowledge"
TOP_K = 4
MAX_DISTANCE = 0.72  # cosine distance; beyond this a "hit" is topic drift
CHUNK_MAX_CHARS = 6000
SNIPPET_MAX_CHARS = 1200

DOC_SOURCES = (
    "LABSTATE.md",
    "TROUBLESHOOTING.md",
    "README.md",
    "gibrish/README.md",
)
DOCS_DIR = "docs"

_model = None
_client = None


# ---------------------------------------------------------------- chunking

def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def chunk_markdown(text: str, source: str) -> list[dict]:
    """Split a markdown doc on h2 headings; TROUBLESHOOTING's h2s are the
    INC-NNN entries, so per-INC chunking falls out of the same rule. The
    preamble before the first h2 rides along as its own chunk."""
    chunks = []
    parts = re.split(r"(?m)^## ", text)
    preamble, sections = parts[0], parts[1:]
    if preamble.strip() and len(preamble.strip()) > 80:
        chunks.append(
            {
                "id": f"doc-{_slug(source)}-preamble",
                "text": preamble.strip()[:CHUNK_MAX_CHARS],
                "meta": {"kind": "doc", "source": source, "section": "preamble"},
            }
        )
    for section in sections:
        title = section.splitlines()[0].strip()
        body = f"## {section.strip()}"[:CHUNK_MAX_CHARS]
        if len(body) < 120:  # heading-only stubs carry no signal
            continue
        chunks.append(
            {
                "id": f"doc-{_slug(source)}-{_slug(title)}",
                "text": body,
                "meta": {"kind": "doc", "source": source, "section": title[:120]},
            }
        )
    return chunks


def collect_doc_chunks(repo: str = REPO_PATH) -> list[dict]:
    chunks = []
    for rel in DOC_SOURCES:
        path = os.path.join(repo, rel)
        if os.path.isfile(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                chunks.extend(chunk_markdown(f.read(), rel))
    docs_dir = os.path.join(repo, DOCS_DIR)
    if os.path.isdir(docs_dir):
        for root, dirs, names in os.walk(docs_dir):
            dirs.sort()
            for name in sorted(names):
                if not name.endswith(".md"):
                    continue
                path = os.path.join(root, name)
                rel = os.path.relpath(path, repo).replace(os.sep, "/")
                with open(path, encoding="utf-8", errors="replace") as f:
                    chunks.extend(chunk_markdown(f.read(), rel))
    return chunks


# ------------------------------------------------------------ log digests

def _loki_range(query: str, start_ns: int, end_ns: int, limit: int) -> list:
    resp = requests.get(
        f"{LOKI_URL}/loki/api/v1/query_range",
        params={
            "query": query,
            "start": str(start_ns),
            "end": str(end_ns),
            "limit": limit,
            "direction": "backward",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("data", {}).get("result", [])


def build_log_chunks(streams: list, day: str, label: str) -> list[dict]:
    """Collapse a day's Loki streams into one digest chunk per host —
    deduped lines with counts, most frequent first. Curated signal, not the
    firehose: retrieval quality dies if the index is full of noise."""
    per_host: dict[str, dict] = {}
    for stream in streams:
        host = stream.get("stream", {}).get("host", "unknown")
        job = stream.get("stream", {}).get("job", "unknown")
        for _ts, line in stream.get("values", []):
            key = (job, line.strip()[:300])
            counts = per_host.setdefault(host, {})
            counts[key] = counts.get(key, 0) + 1

    chunks = []
    for host, counts in sorted(per_host.items()):
        ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:40]
        total = sum(counts.values())
        lines = [f"{label} digest for host {host} on {day} ({total} lines):"]
        for (job, line), n in ordered:
            suffix = f" (x{n})" if n > 1 else ""
            lines.append(f"  [{job}] {line}{suffix}")
        chunks.append(
            {
                "id": f"log-{_slug(label)}-{day}-{_slug(host)}",
                "text": "\n".join(lines)[:CHUNK_MAX_CHARS],
                "meta": {"kind": "log", "source": f"loki/{label}", "day": day,
                         "host": host},
            }
        )
    return chunks


def collect_log_chunks(now: float | None = None) -> list[dict]:
    """Last 24h of error-ish lines plus ISH audit events, digested per host."""
    now = now or time.time()
    end_ns = int(now * 1e9)
    start_ns = int((now - 86400) * 1e9)
    day = time.strftime("%Y-%m-%d", time.localtime(now - 43200))

    errors = _loki_range(
        '{host=~".+"} |~ "(?i)(error|critical|failed)"', start_ns, end_ns, 1000
    )
    audit = _loki_range('{job="ish"}', start_ns, end_ns, 500)
    return build_log_chunks(errors, day, "errors") + build_log_chunks(
        audit, day, "ish-audit"
    )


def archive_log_chunks(chunks: list[dict]) -> str | None:
    """Persist digests as JSONL so log knowledge outlives Loki retention."""
    if not chunks:
        return None
    day = chunks[0]["meta"].get("day", "unknown")
    path = os.path.join(RAG_DATA, "log-archive", f"{day}.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")
    return path


# ----------------------------------------------------------- embed + store

def _embedder():
    global _model
    if _model is None:
        from fastembed import TextEmbedding

        _model = TextEmbedding(
            model_name=EMBED_MODEL,
            cache_dir=os.path.join(RAG_DATA, "fastembed"),
        )
    return _model


def _collection():
    global _client
    if _client is None:
        import chromadb

        _client = chromadb.PersistentClient(path=os.path.join(RAG_DATA, "chroma"))
    return _client.get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def _upsert(col, chunks: list[dict]) -> None:
    if not chunks:
        return
    # nomic embeds passages and queries with different prefixes — fastembed's
    # passage_embed/query_embed handle that; Chroma just stores vectors.
    # batch_size is load-bearing: chunks run up to ~1500 tokens and ONNX
    # attention memory scales with batch x seq^2 — the default batch OOM-killed
    # the container (exit 137) on the very first ingest. 4 at a time is
    # gentle on RAM and still embeds the whole corpus in seconds.
    embeddings = [e.tolist() for e in _embedder().passage_embed(
        [c["text"] for c in chunks], batch_size=4
    )]
    col.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[c["meta"] for c in chunks],
    )


def ingest() -> dict:
    """Full ingest: docs rebuilt wholesale, last-24h log digests upserted
    idempotently and archived. Returns counts for the caller/n8n run log."""
    started = time.time()
    col = _collection()

    doc_chunks = collect_doc_chunks()
    existing = col.get(where={"kind": "doc"}, include=[])["ids"]
    if existing:
        col.delete(ids=existing)
    _upsert(col, doc_chunks)

    log_error = None
    log_chunks = []
    try:
        log_chunks = collect_log_chunks()
        archive_log_chunks(log_chunks)
        _upsert(col, log_chunks)
    except Exception as exc:  # Loki down must not sink the docs ingest
        log_error = str(exc)

    return {
        "doc_chunks": len(doc_chunks),
        "log_chunks": len(log_chunks),
        "log_error": log_error,
        "total_in_store": col.count(),
        "took_s": round(time.time() - started, 1),
    }


# -------------------------------------------------------------- retrieval

def format_knowledge_block(documents: list, metadatas: list) -> str:
    lines = [
        "RELEVANT LAB KNOWLEDGE (retrieved from repo docs / log archive — "
        "cite the source in brackets when you use it; it may predate the "
        "live state above, which always wins on current values):"
    ]
    for doc, meta in zip(documents, metadatas):
        src = meta.get("source", "?")
        section = meta.get("section") or meta.get("day") or ""
        tag = f"[{src}#{section}]" if section else f"[{src}]"
        snippet = doc[:SNIPPET_MAX_CHARS]
        lines.append(f"--- {tag}\n{snippet}")
    return "\n".join(lines)


def knowledge_block(query: str) -> str:
    """Top-k retrieval rendered for the system prompt. Any failure (store
    empty, model missing, first run not done) degrades to no block — the
    bot must keep answering exactly as it did pre-RAG."""
    try:
        col = _collection()
        if col.count() == 0:
            return ""
        embedding = next(_embedder().query_embed(query)).tolist()
        res = col.query(
            query_embeddings=[embedding],
            n_results=TOP_K,
            include=["documents", "metadatas", "distances"],
        )
        docs, metas, dists = (
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
        )
        keep = [i for i, d in enumerate(dists) if d <= MAX_DISTANCE]
        if not keep:
            return ""
        return format_knowledge_block(
            [docs[i] for i in keep], [metas[i] for i in keep]
        )
    except Exception:
        return ""
