"""Capstone 3 (Research): Functional, security, and memory tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from capstone_3_research.agent import run_agent
from capstone_3_research.ingest import chunk_markdown, ingest_domain_kb
from capstone_3_research.memory import EpisodicMemory
from capstone_3_research.tools import (
    read_papers,
    list_dir,
    query_standards,
    write_report,
    find_pareto_frontier,
    export_bibtex_summary,
)


def test_research_synthesis_self_heal_and_recall(tmp_path: Path):
    shutil.copytree(
        Path(__file__).resolve().parent / "data",
        tmp_path / "data"
    )

    goal = "Synthesize edge ECE literature benchmarks and flag production studies."

    r1 = run_agent(goal, workdir=tmp_path, mock_llm=True)

    trace1 = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    assert (tmp_path / "out" / "research_report.md").exists()

    r2 = run_agent(goal, workdir=tmp_path, mock_llm=True)

    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]

    (tmp_path / "data" / "nan_paper.json").write_text(
        '[{"paper_id": "P1", "latency_ms": null, "f1_score": 0.9}]',
        encoding="utf-8"
    )

    res = read_papers(tmp_path, "data/nan_paper.json")

    assert res["ok"] is True
    assert len(res["quarantined"]) == 1


def test_read_papers_rejects_invalid_metrics(tmp_path: Path):
    data = [
        {"paper_id": "P1", "latency_ms": None, "f1_score": 0.9},
        {"paper_id": "P2", "latency_ms": "NaN", "f1_score": 0.9},
        {"paper_id": "P3", "latency_ms": 10, "f1_score": "NaN"},
        {"paper_id": "P4", "latency_ms": "Inf", "f1_score": 0.9},
        {"paper_id": "P5", "latency_ms": True, "f1_score": 0.9},
        {"paper_id": "P6", "latency_ms": -5.0, "f1_score": 0.9},
        {"paper_id": "P7", "latency_ms": 10, "f1_score": 1.25},
        {"paper_id": "P8", "latency_ms": 10, "f1_score": 0.9},
    ]

    (tmp_path / "papers.json").write_text(
        json.dumps(data),
        encoding="utf-8"
    )

    result = read_papers(tmp_path, "papers.json")

    assert result["ok"] is True
    assert len(result["records"]) == 1
    assert result["records"][0]["paper_id"] == "P8"
    assert len(result["quarantined"]) == 7


@pytest.mark.parametrize("content", ["null", '{"paper_id": "P1"}', '"text"'])
def test_read_papers_rejects_wrong_root_type(tmp_path: Path, content: str):
    (tmp_path / "wrong.json").write_text(content, encoding="utf-8")

    result = read_papers(tmp_path, "wrong.json")

    assert result["ok"] is False
    assert result["error"] == "SchemaError"


def test_read_papers_rejects_unsafe_path(tmp_path: Path):
    result = read_papers(tmp_path, "../../outside.json")

    assert result["ok"] is False
    assert result["error"] == "PermissionError"


def test_list_dir_rejects_unsafe_path_and_null(tmp_path: Path):
    unsafe = list_dir(tmp_path, "../../")

    assert unsafe["ok"] is False
    assert unsafe["error"] == "PermissionError"

    null_result = list_dir(tmp_path, None)

    assert null_result["ok"] is False


def test_write_report_rejects_unsafe_path_and_null(tmp_path: Path):
    unsafe = write_report(
        tmp_path,
        "../../outside.txt",
        "This should not be written."
    )

    assert unsafe["ok"] is False
    assert unsafe["error"] == "PermissionError"

    null_result = write_report(
        tmp_path,
        None,
        "Test content"
    )

    assert null_result["ok"] is False

    null_content = write_report(
        tmp_path,
        "out/null.txt",
        None
    )

    assert null_content["ok"] is False


def test_find_pareto_frontier(tmp_path: Path):
    records = [
        {"paper_id": "A", "latency_ms": 10, "f1_score": 0.90},
        {"paper_id": "B", "latency_ms": 12, "f1_score": 0.95},
        {"paper_id": "C", "latency_ms": 15, "f1_score": 0.80},
        {"paper_id": "D", "latency_ms": None, "f1_score": 0.99},
    ]

    result = find_pareto_frontier(tmp_path, records)

    assert result["ok"] is True

    frontier_ids = {
        paper["paper_id"] for paper in result["frontier"]
    }

    assert frontier_ids == {"A", "B"}
    assert result["rejected_invalid"] == 1


def test_export_bibtex_summary(tmp_path: Path):
    papers = [
        {
            "paper_id": "ECE-2025-101",
            "title": "Edge AI Research",
            "authors": "Demo Author",
            "year": 2025,
        }
    ]

    result = export_bibtex_summary(
        tmp_path,
        papers,
        "out/test_summary.bib"
    )

    assert result["ok"] is True
    assert result["papers_exported"] == 1

    bib_file = tmp_path / "out" / "test_summary.bib"

    assert bib_file.exists()
    assert "@article" in bib_file.read_text(encoding="utf-8")


def test_export_bibtex_rejects_unsafe_path(tmp_path: Path):
    result = export_bibtex_summary(
        tmp_path,
        [],
        "../outside.bib"
    )

    assert result["ok"] is False
    assert result["error"] == "PermissionError"


def test_ingest_preserves_sections_and_cleans_stale_chunks(tmp_path: Path):
    data_dir = tmp_path / "data"
    db_dir = tmp_path / "capstone_memory"
    data_dir.mkdir(parents=True, exist_ok=True)
    spec_file = data_dir / "rules.md"
    spec_file.write_text(
        "# Latency Targets\n- Real-time cutoff: latency_ms <= 30.0 ms.\n- Old rule to remove later.\n",
        encoding="utf-8",
    )

    chunks = chunk_markdown(spec_file.read_text(encoding="utf-8"), "rules.md")
    assert len(chunks) == 2
    assert all(c["section"] == "Latency Targets" for c in chunks)

    count1 = ingest_domain_kb(data_dir, db_dir)
    assert count1 == 2

    spec_file.write_text(
        "# Latency Targets\n- Tightened cutoff: latency_ms <= 20.0 ms.\n",
        encoding="utf-8",
    )
    count2 = ingest_domain_kb(data_dir, db_dir)
    assert count2 == 1


def test_query_standards_hybrid_ranking_and_validation(tmp_path: Path):
    data_dir = tmp_path / "data"
    db_dir = tmp_path / "capstone_memory"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "guide.md").write_text(
        "# Edge Rules\n"
        "- Acceptable inference latency: latency_ms <= 45.0 ms.\n"
        "- Minimum diagnostic score: f1_score >= 0.88.\n"
        "- Unrelated documentation note about lab formatting.\n",
        encoding="utf-8",
    )
    ingest_domain_kb(data_dir, db_dir)

    bad = query_standards(tmp_path, "   ")
    assert bad["ok"] is False

    res = query_standards(tmp_path, "latency_ms threshold", top_k=2)
    assert res["ok"] is True
    assert len(res["hits"]) >= 1
    assert "latency_ms" in res["hits"][0]["text"]
    assert res["hits"][0]["source"] == "guide.md"
    assert res["hits"][0]["section"] == "Edge Rules"
    assert "score" in res["hits"][0]


def test_agent_rag_thresholds_from_standards(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "benchmark_metrics.md").write_text(
        "# Custom Edge Benchmark\n"
        "- Strict latency target: latency_ms <= 15.0 ms.\n"
        "- Strict quality target: f1_score >= 0.90.\n",
        encoding="utf-8",
    )
    (data_dir / "paper_abstracts.json").write_text(
        json.dumps([
            {"paper_id": "FAST-1", "latency_ms": 12.0, "f1_score": 0.95},
            {"paper_id": "SLOW-2", "latency_ms": 25.0, "f1_score": 0.96},
        ]),
        encoding="utf-8",
    )

    run_agent("Filter papers by custom RAG thresholds.", workdir=tmp_path, mock_llm=True)
    report = (tmp_path / "out" / "research_report.md").read_text(encoding="utf-8")
    prod_line = next(line for line in report.splitlines() if "Production-Ready Studies" in line)
    assert "FAST-1" in prod_line
    assert "SLOW-2" not in prod_line
    assert "latency_ms <= 15.0" in report
    assert "benchmark_metrics.md" in report


def test_dataset_and_episodic_memory_extensions(tmp_path: Path):
    data_dir = Path(__file__).resolve().parent / "data"
    md_files = sorted(p.name for p in data_dir.glob("*.md"))
    assert len(md_files) >= 2

    res = read_papers(Path(__file__).resolve().parent, "data/paper_abstracts.json")
    assert res["ok"] is True
    assert len(res["records"]) >= 10
    assert len(res["quarantined"]) >= 2

    mem = EpisodicMemory(tmp_path / "capstone_memory")
    mem.store_aar(
        "Synthesize edge ECE literature benchmarks and flag production studies.",
        "Inspect data/paper_abstracts.json directly before querying RAG.",
        4,
        quarantined_count=3,
        standards_used=["benchmark_metrics.md", "tinyml_hardware_constraints.md"],
    )
    recalled = mem.recall("synthesize EDGE ece literature benchmarks")
    assert len(recalled) >= 1
    assert recalled[0]["metadata"]["quarantined_count"] == 3

