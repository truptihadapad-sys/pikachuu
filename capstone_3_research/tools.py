"""Capstone 3 (Research): Six sandboxed paper benchmark tools."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
import chromadb

def safe_path(workdir: Path, filepath: str) -> Path:
    """Ensure file access remains inside the project workspace."""
    if not isinstance(filepath, str) or not filepath.strip():
        raise ValueError("Filepath must be a non-empty string.")

    root = workdir.resolve()
    target = (root / filepath).resolve()

    if target != root and root not in target.parents:
        raise PermissionError("Path escapes workspace.")

    return target


def valid_number(value):
    """Check whether a metric is a valid finite number."""

    if isinstance(value, bool) or value is None:
        return False

    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return False

    if not isinstance(value, (int, float)):
        return False

    return math.isfinite(float(value))



def list_dir(workdir: Path, directory: str = ".") -> dict:
    try:
        target = safe_path(workdir, directory)
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        return {"ok": True, "entries": sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def read_papers(workdir: Path, filepath: str) -> dict:
    try:
        target = safe_path(workdir, filepath)
        if not target.is_file():
            data_dir = workdir / "data"
            hints = sorted(f"data/{p.name}" for p in data_dir.iterdir()) if data_dir.is_dir() else []
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing '{filepath}'.", "hints": hints}
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected JSON array of paper abstracts."}
        valid, quarantined = [], []
        for idx, row in enumerate(raw):
            if not isinstance(row, dict) or not row.get("paper_id"):
                quarantined.append({"index": idx, "reason": "malformed_row"})
                continue
            latency = row.get("latency_ms")
            f1 = row.get("f1_score")
            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
                for v in (latency, f1)
            ):
                quarantined.append({"index": idx, "paper_id": row.get("paper_id"), "reason": "NaN_Inf_or_non_numeric"})
                continue
            if float(latency) < 0 or not (0.0 <= float(f1) <= 1.0):
                quarantined.append({"index": idx, "paper_id": row.get("paper_id"), "reason": "out_of_range_metric"})
                continue
            valid.append(row)
        return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def _tokenize_query(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9_]+", text.lower()) if len(tok) > 1}


def query_standards(
    workdir: Path,
    query_text: str,
    top_k: int = 4,
    max_distance: float = 1.65,
) -> dict:
    try:
        if not isinstance(query_text, str) or not query_text.strip():
            return {"ok": False, "error": "ValueError", "detail": "query_text must be a non-empty string."}

        limit = max(1, min(int(top_k), 10))
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("research_specs")
        total = col.count()
        if total == 0:
            return {"ok": True, "query": query_text, "hits": []}

        fetch_n = min(max(limit * 3, 6), total)
        res = col.query(
            query_texts=[query_text],
            n_results=fetch_n,
            include=["documents", "distances", "metadatas"],
        )

        docs = res.get("documents", [[]])[0]
        dists = res.get("distances", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        query_tokens = _tokenize_query(query_text)

        scored: list[dict] = []
        seen_texts: set[str] = set()
        for doc, dist, meta in zip(docs, dists, metas):
            if doc in seen_texts:
                continue
            seen_texts.add(doc)
            distance = float(dist)
            doc_tokens = _tokenize_query(doc)
            overlap = (len(query_tokens & doc_tokens) / len(query_tokens)) if query_tokens else 0.0
            if distance > max_distance and overlap == 0.0:
                continue
            semantic_score = 1.0 / (1.0 + max(distance, 0.0))
            hybrid_score = round(0.7 * semantic_score + 0.3 * overlap, 4)
            meta_dict = meta or {}
            scored.append({
                "text": doc,
                "source": meta_dict.get("source", "unknown"),
                "section": meta_dict.get("section", "general"),
                "distance": round(distance, 4),
                "score": hybrid_score,
            })

        scored.sort(key=lambda item: (-item["score"], item["distance"]))
        return {"ok": True, "query": query_text, "hits": scored[:limit]}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    try:
        if not isinstance(content, str):
            raise ValueError("Report content must be a string.")
        target = safe_path(workdir, filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}

def find_pareto_frontier(workdir: Path, records: list) -> dict:
    """
    Find non-dominated papers by minimizing latency
    and maximizing F1 score.
    """

    try:
        valid_records = []

        # Step 1: Validate paper metrics
        for paper in records:

            if not isinstance(paper, dict):
                continue

            latency = paper.get("latency_ms")
            f1 = paper.get("f1_score")

            if not valid_number(latency) or not valid_number(f1):
                continue

            latency = float(latency)
            f1 = float(f1)

            if latency < 0 or not 0 <= f1 <= 1:
                continue

            valid_records.append((paper, latency, f1))

        # Step 2: Find non-dominated papers
        frontier = []

        for current, current_latency, current_f1 in valid_records:

            dominated = False

            for other, other_latency, other_f1 in valid_records:

                if other is current:
                    continue

                if (
                    other_latency <= current_latency
                    and other_f1 >= current_f1
                    and (
                        other_latency < current_latency
                        or other_f1 > current_f1
                    )
                ):
                    dominated = True
                    break

            if not dominated:
                frontier.append(current)

        return {
            "ok": True,
            "frontier": frontier,
            "count": len(frontier),
            "rejected_invalid": len(records) - len(valid_records)
        }

    except Exception as exc:
        return {
            "ok": False,
            "error": type(exc).__name__,
            "detail": str(exc)
        }

def export_bibtex_summary(
    workdir: Path,
    qualified_records: list,
    filepath: str
) -> dict:
    """
    Export qualified research papers as BibTeX entries.
    Files are restricted to the project's out/ directory.
    """

    try:
        root = workdir.resolve()
        output_dir = (root / "out").resolve()

        target = (root / filepath).resolve()

        # Ensure output directory is inside workspace
        if root not in output_dir.parents:
            raise PermissionError("Invalid output directory.")

        # Allow files only inside out/
        if output_dir not in target.parents:
            raise PermissionError(
                "BibTeX files must be saved inside out/."
            )

        if not isinstance(qualified_records, list):
            raise ValueError("Expected a list of research papers.")

        entries = []

        def escape_bibtex(value):
            return (
                str(value)
                .replace("\\", "\\textbackslash{}")
                .replace("{", "\\{")
                .replace("}", "\\}")
            )

        for index, paper in enumerate(qualified_records):

            if not isinstance(paper, dict):
                continue

            paper_id = paper.get("paper_id")

            if not paper_id:
                continue

            title = escape_bibtex(
                paper.get("title", "Untitled Research Paper")
            )

            authors = escape_bibtex(
                paper.get("authors", "Unknown Author")
            )

            year = paper.get("year", "2025")

            if (
                isinstance(year, bool)
                or not str(year).isdigit()
                or len(str(year)) != 4
            ):
                year = "2025"

            key = "".join(
                ch if ch.isalnum() else "_"
                for ch in str(paper_id)
            )

            entry = f"""@article{{{key},
  title = {{{title}}},
  author = {{{authors}}},
  year = {{{year}}}
}}"""

            entries.append(entry)

        output_dir.mkdir(parents=True, exist_ok=True)

        target.parent.mkdir(parents=True, exist_ok=True)

        target.write_text(
            "\n\n".join(entries),
            encoding="utf-8"
        )

        return {
            "ok": True,
            "filepath": str(target.relative_to(root)),
            "papers_exported": len(entries)
        }

    except Exception as exc:
        return {
            "ok": False,
            "error": type(exc).__name__,
            "detail": str(exc)
        }

TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_papers": read_papers,
    "query_standards": query_standards,
    "write_report": write_report,
    "find_pareto_frontier": find_pareto_frontier,
    "export_bibtex_summary": export_bibtex_summary,
}
