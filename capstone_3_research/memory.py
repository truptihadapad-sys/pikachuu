"""Capstone 3 (Research): Save and recall distilled AAR lessons in ChromaDB."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
import chromadb


def _normalize_goal(goal: str) -> str:
    return " ".join(goal.strip().lower().split())


def _tokenize(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9_]+", text.lower()) if len(tok) > 2}


class EpisodicMemory:
    """Persistent ChromaDB episodic memory storing distilled After-Action Rules."""

    def __init__(self, db_dir: Path) -> None:
        db_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(db_dir))
        self.col = self.client.get_or_create_collection("research_episodic_aar")

    def store_aar(
        self,
        goal: str,
        lesson: str,
        steps: int,
        *,
        quarantined_count: int = 0,
        standards_used: list[str] | None = None,
    ) -> str:
        normalized = _normalize_goal(goal)
        doc_id = "aar_" + hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]
        clean_lesson = " ".join(lesson.split())[:260]
        sources_csv = ",".join(sorted(set(standards_used or [])))
        self.col.upsert(
            documents=[f"Goal: {goal.strip()[:120]} | Lesson: {clean_lesson}"],
            ids=[doc_id],
            metadatas=[{
                "category": "aar_lesson",
                "steps": int(steps),
                "quarantined_count": int(quarantined_count),
                "standards_used": sources_csv,
                "goal_norm": normalized[:160],
            }],
        )
        return doc_id

    def recall(self, goal: str, top_k: int = 2, max_distance: float = 1.65) -> list[dict]:
        total = self.col.count()
        if total == 0:
            return []
        fetch_n = min(max(top_k * 2, 4), total)
        res = self.col.query(
            query_texts=[_normalize_goal(goal)],
            n_results=fetch_n,
            include=["documents", "distances", "metadatas"],
        )
        goal_tokens = _tokenize(goal)
        matches: list[dict] = []
        seen: set[str] = set()
        for doc, dist, meta in zip(
            res.get("documents", [[]])[0],
            res.get("distances", [[]])[0],
            res.get("metadatas", [[]])[0],
        ):
            if doc in seen:
                continue
            distance = float(dist)
            overlap = len(goal_tokens & _tokenize(doc)) / len(goal_tokens) if goal_tokens else 0.0
            if distance <= max_distance or overlap >= 0.4:
                seen.add(doc)
                matches.append({
                    "lesson": doc,
                    "distance": round(distance, 4),
                    "metadata": meta or {},
                })
        matches.sort(key=lambda item: item["distance"])
        return matches[:top_k]
