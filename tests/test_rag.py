"""Tests for the v0.5 RAG layer — chunking, log digests, retrieval formatting.

Pure-logic tests only: chromadb/fastembed are imported lazily inside rag's
store functions, so this suite runs without either installed and never
touches Loki or disk outside tmp_path.

Run from repo root:  pytest gibrish/tests/test_rag.py -v
"""

import json
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gibr")
)

import rag

TROUBLESHOOTING = """# TROUBLESHOOTING.md — Incident Log

Chronological record of outages.

---

## INC-034 — GIBR bot mass-flagged 7 CTs on load: LXC /proc/loadavg is the host's

Proxmox's lxcfs runs without -l, so /proc/loadavg inside every CT is the
host's loadavg verbatim. Fixed via LOADAVG_REAL_HOSTS in tools.py.

---

## INC-033 — GIBR bot false-flagged netbox swap

LXC swap buckets fill with parked idle pages and read near-100% forever.
Swap breach now requires memory pressure to FLAG.

## INC-032
"""


class TestChunkMarkdown:
    def test_splits_per_h2_section(self):
        chunks = rag.chunk_markdown(TROUBLESHOOTING, "TROUBLESHOOTING.md")
        sections = [c["meta"]["section"] for c in chunks]
        assert any(s.startswith("INC-034") for s in sections)
        assert any(s.startswith("INC-033") for s in sections)

    def test_heading_only_stub_dropped(self):
        chunks = rag.chunk_markdown(TROUBLESHOOTING, "TROUBLESHOOTING.md")
        # the bare "## INC-032" line has no body — it carries no signal
        assert not any(c["meta"]["section"] == "INC-032" for c in chunks)

    def test_ids_are_stable_and_unique(self):
        a = rag.chunk_markdown(TROUBLESHOOTING, "TROUBLESHOOTING.md")
        b = rag.chunk_markdown(TROUBLESHOOTING, "TROUBLESHOOTING.md")
        assert [c["id"] for c in a] == [c["id"] for c in b]
        assert len({c["id"] for c in a}) == len(a)

    def test_chunk_text_capped(self):
        huge = "## Big\n" + "x" * 20000
        chunks = rag.chunk_markdown(huge, "LABSTATE.md")
        assert len(chunks[0]["text"]) <= rag.CHUNK_MAX_CHARS

    def test_all_chunks_marked_kind_doc(self):
        for c in rag.chunk_markdown(TROUBLESHOOTING, "TROUBLESHOOTING.md"):
            assert c["meta"]["kind"] == "doc"


class TestCollectDocChunks:
    def test_reads_repo_sources(self, tmp_path):
        (tmp_path / "LABSTATE.md").write_text(
            "# LABSTATE\n\n## Containers\n" + "c" * 200
        )
        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "note.md").write_text("## Runbook\n" + "r" * 200)
        (tmp_path / "docs" / "skip.txt").write_text("not markdown")
        (tmp_path / "docs" / "runbooks").mkdir()
        (tmp_path / "docs" / "runbooks" / "grafana.md").write_text(
            "## Restart procedure\n" + "g" * 200
        )
        chunks = rag.collect_doc_chunks(repo=str(tmp_path))
        sources = {c["meta"]["source"] for c in chunks}
        assert sources == {
            "LABSTATE.md",
            "docs/note.md",
            "docs/runbooks/grafana.md",
        }


class TestLogDigests:
    STREAMS = [
        {
            "stream": {"host": "netbox", "job": "docker"},
            "values": [["1", "error: db timeout"], ["2", "error: db timeout"]],
        },
        {
            "stream": {"host": "pihole", "job": "syslog"},
            "values": [["3", "FAILED to resolve upstream"]],
        },
    ]

    def test_one_digest_chunk_per_host(self):
        chunks = rag.build_log_chunks(self.STREAMS, "2026-07-11", "errors")
        assert [c["meta"]["host"] for c in chunks] == ["netbox", "pihole"]

    def test_dedup_with_counts(self):
        chunks = rag.build_log_chunks(self.STREAMS, "2026-07-11", "errors")
        netbox = next(c for c in chunks if c["meta"]["host"] == "netbox")
        assert "error: db timeout (x2)" in netbox["text"]
        assert "(2 lines)" in netbox["text"]

    def test_idempotent_ids(self):
        a = rag.build_log_chunks(self.STREAMS, "2026-07-11", "errors")
        b = rag.build_log_chunks(self.STREAMS, "2026-07-11", "errors")
        assert [c["id"] for c in a] == [c["id"] for c in b]
        assert a[0]["meta"]["kind"] == "log"

    def test_archive_writes_jsonl(self, tmp_path, monkeypatch):
        monkeypatch.setattr(rag, "RAG_DATA", str(tmp_path))
        chunks = rag.build_log_chunks(self.STREAMS, "2026-07-11", "errors")
        path = rag.archive_log_chunks(chunks)
        lines = open(path).read().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["meta"]["host"] == "netbox"

    def test_archive_empty_is_noop(self, tmp_path, monkeypatch):
        monkeypatch.setattr(rag, "RAG_DATA", str(tmp_path))
        assert rag.archive_log_chunks([]) is None


class TestKnowledgeBlock:
    def test_format_cites_source_and_section(self):
        block = rag.format_knowledge_block(
            ["LXC loadavg is the host's"],
            [{"source": "TROUBLESHOOTING.md", "section": "INC-034 — loadavg"}],
        )
        assert "[TROUBLESHOOTING.md#INC-034 — loadavg]" in block
        assert "LXC loadavg is the host's" in block
        assert "live state above, which always wins" in block

    def test_snippets_capped(self):
        block = rag.format_knowledge_block(
            ["y" * 20000], [{"source": "LABSTATE.md", "section": "s"}]
        )
        assert len(block) < rag.SNIPPET_MAX_CHARS + 500

    def test_any_failure_degrades_to_empty(self, monkeypatch):
        # no chromadb installed / store missing → must be silent
        monkeypatch.setattr(
            rag, "_collection", lambda: (_ for _ in ()).throw(RuntimeError("down"))
        )
        assert rag.knowledge_block("what was INC-034?") == ""
