"""Capstone 3 (Research): Save benchmark rules to ChromaDB safely."""

from __future__ import annotations

import re
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")


def chunk_markdown(text: str, source: str, max_chars: int = 450, overlap_chars: int = 80) -> list[dict]:
    """Split markdown into section-aware chunks while keeping discrete rules intact."""
    chunks: list[dict] = []
    section = Path(source).stem
    buffer: list[str] = []

    def flush_buffer() -> None:
        if not buffer:
            return
        body = "\n".join(buffer).strip()
        buffer.clear()
        if len(body) <= 10:
            return
        prefix = f"[{section}] "
        if len(prefix) + len(body) <= max_chars:
            chunks.append({"text": f"{prefix}{body}", "source": source, "section": section})
            return
        step = max(1, max_chars - overlap_chars - len(prefix))
        start = 0
        while start < len(body):
            part = body[start : start + max_chars - len(prefix)].strip()
            if len(part) > 10:
                chunks.append({"text": f"{prefix}{part}", "source": source, "section": section})
            if start + max_chars - len(prefix) >= len(body):
                break
            start += step

    for raw_line in text.splitlines():
        clean = raw_line.strip()
        heading_match = _HEADING_RE.match(clean)
        if heading_match:
            flush_buffer()
            section = heading_match.group(2).strip()
            continue
        if not clean:
            flush_buffer()
            continue
        if clean.startswith(("-", "*")) and buffer:
            flush_buffer()
        buffer.append(clean)
        if clean.startswith(("-", "*")):
            flush_buffer()

    flush_buffer()
    return chunks


def ingest_domain_kb(data_dir: Path | None = None, db_dir: Path | None = None) -> int:
    data_dir = data_dir or (BASE_DIR / "data")
    db_dir = db_dir or (BASE_DIR / "capstone_memory")
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    col = client.get_or_create_collection("research_specs")

    active_sources = {p.name for p in sorted(data_dir.glob("*.md"))}
    existing = col.get(include=["metadatas"])
    stale_ids = [
        doc_id
        for doc_id, meta in zip(existing.get("ids", []), existing.get("metadatas", []))
        if not meta or meta.get("source") not in active_sources
    ]
    if stale_ids:
        col.delete(ids=stale_ids)

    docs, ids, metas = [], [], []
    for p in sorted(data_dir.glob("*.md")):
        col.delete(where={"source": p.name})
        text = p.read_text(encoding="utf-8")
        for idx, chunk in enumerate(chunk_markdown(text, p.name)):
            docs.append(chunk["text"])
            ids.append(f"{p.name}::{idx}")
            metas.append({"source": chunk["source"], "section": chunk["section"], "chunk_index": idx})

    if docs:
        col.upsert(documents=docs, ids=ids, metadatas=metas)
    return col.count()


if __name__ == "__main__":
    print(f"Indexed {ingest_domain_kb()} research benchmark standards.")
