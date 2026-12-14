"""Tests for the single-pass GraphRAG.run_workflow() contract."""
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.config import RAGConfig
from models.bihypo.graphrag import GraphRAG


def test_build_unique_sources_deduplicates():
    rag = GraphRAG(strategy="bihypo")
    rows = [
        {"title": "DocA", "sent_id": 1, "text": "x"},
        {"title": "DocA", "sent_id": 1, "text": "x"},
        {"doc": "DocB", "sent_id": 2, "text": "y"},
        {"sent_id": 0, "text": "z"},
    ]
    sources = rag._build_unique_sources(rows)  # noqa: SLF001
    assert len(sources) == 3
    assert sources[2]["doc"] == "Unknown"
    assert "page" not in sources[0]


@pytest.mark.asyncio
async def test_run_workflow_branches_and_empty_context(monkeypatch):
    rag = GraphRAG(strategy="bihypo")
    rag.llm = MagicMock()
    rag.llm.generate_response = AsyncMock(return_value="Christopher Nolan")
    rag.graph_search = AsyncMock(  # type: ignore[method-assign]
        return_value=("ctx", [{"title": "Inception", "sent_id": 0, "text": "Nolan", "combined_score": 0.9}])
    )
    rag.retrieve = AsyncMock(  # type: ignore[method-assign]
        return_value=("ctx", [{"title": "Inception", "sent_id": 0, "text": "Nolan", "combined_score": 0.9}])
    )

    monkeypatch.setattr(RAGConfig, "GRAPH_HOP_DEPTH", 1)
    ans, srcs, trace = await rag.run_workflow("Who directed Inception?")
    assert ans == "Christopher Nolan"
    assert len(srcs) == 1
    assert trace[0]["step"] == "retrieve"
    assert trace[1]["step"] == "synthesis"
    rag.graph_search.assert_awaited_once()
    rag.retrieve.assert_not_awaited()

    monkeypatch.setattr(RAGConfig, "GRAPH_HOP_DEPTH", 0)
    monkeypatch.setattr(RAGConfig, "ENABLE_BRIDGE_EXPANSION", False)
    await rag.run_workflow("Who directed Inception?")
    rag.retrieve.assert_awaited_once()

    rag.llm.generate_response.reset_mock()
    rag.retrieve = AsyncMock(return_value=("", []))  # type: ignore[method-assign]
    ans_empty, srcs_empty, trace_empty = await rag.run_workflow("Unknown?")
    assert ans_empty == "Insufficient evidence."
    assert srcs_empty == []
    assert trace_empty[1]["output"]["reason"] == "empty_context"
    rag.llm.generate_response.assert_not_awaited()
