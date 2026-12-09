"""Live integration smoke tests (run explicitly with `-m integration`)."""
import asyncio
from typing import Dict, Iterable, Tuple

import httpx
import pytest

from core.config import RAGConfig
from core.neo4j_service import Neo4jService
from core.vllm_client import VLLMClient
from models.bihypo.graphrag import GraphRAG
from models.naive.naive_rag import NaiveRAG


def _build_health_checks() -> Dict[str, Tuple[str, set[int]]]:
    return {
        "generation": (f"{RAGConfig.VLLM_URL.rstrip('/')}/models", {200, 401}),
        "embedding": (f"{RAGConfig.VLLM_EMBED_URL.rstrip('/')}/models", {200, 401}),
    }


async def _endpoint_ready(url: str, ok_codes: Iterable[int]) -> bool:
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            res = await client.get(url)
        return res.status_code in set(ok_codes)
    except Exception:
        return False


async def _require_live_services() -> None:
    health_checks = _build_health_checks()
    checks = await asyncio.gather(*[_endpoint_ready(url, codes) for url, codes in health_checks.values()])
    missing = [name for name, is_ok in zip(health_checks.keys(), checks, strict=False) if not is_ok]
    if missing:
        pytest.skip(f"Live integration services not ready: {', '.join(missing)}")

    neo4j = Neo4jService()
    try:
        rows = await asyncio.wait_for(neo4j.execute_query("RETURN 1 AS ok"), timeout=10.0)
    except Exception as exc:
        await Neo4jService.global_close()
        pytest.skip(f"Live integration Neo4j bolt not ready: {exc}")
    await Neo4jService.global_close()
    if not rows or rows[0].get("ok") != 1:
        pytest.skip("Live integration Neo4j bolt returned unexpected result.")


@pytest.mark.asyncio
@pytest.mark.integration
async def test_live_service_healthchecks():
    await _require_live_services()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_live_vllm_client_minimal_calls():
    await _require_live_services()
    client = VLLMClient()
    try:
        response = await client.generate_response([{"role": "user", "content": "Reply with exactly OK"}], temperature=0.0)
        assert isinstance(response, str) and response.strip()
        embedding = await client.get_embedding("integration_smoke_token")
        assert len(embedding) == RAGConfig.EMBEDDING_DIMENSIONS
    finally:
        await VLLMClient.global_close()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_live_naive_index_retrieve_roundtrip():
    await _require_live_services()
    rag = NaiveRAG(strategy="naive", corpus_tag="it_live")
    token = "integration_live_unique_token_90210"
    await rag.neo4j.execute_query(f"MATCH (n:{rag.chunk_label}) DETACH DELETE n")
    try:
        await rag.index_document("it_doc.txt", f"Title: Smoke\n{token} was founded in 2020.\n")
        await asyncio.sleep(1.0)
        ctx, nodes = await rag.retrieve(token, top_k=3)
        assert nodes and token in ctx
    finally:
        await rag.neo4j.execute_query(f"MATCH (n:{rag.chunk_label}) DETACH DELETE n")
        await Neo4jService.global_close()
        await VLLMClient.global_close()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_live_graphrag_index_retrieve_roundtrip():
    await _require_live_services()
    rag = GraphRAG(strategy="bihypo", corpus_tag="it_live_graph")
    token = "graphrag_live_unique_token_77403"
    await rag.neo4j.execute_query(f"MATCH (n:{rag.indexer.chunk_label}) DETACH DELETE n")
    await rag.neo4j.execute_query(f"MATCH (d:{rag.indexer.doc_label}) DETACH DELETE d")
    try:
        await rag.index_document(
            "graph_smoke.txt",
            f"Title: SmokeDoc\nThe {token} system was built in Seoul. It uses bidirectional graphs for multi-hop QA.\n",
        )
        await rag.flush_graph_batch()
        await rag.build_all_hop_edges()
        await asyncio.sleep(1.0)
        ctx, nodes = await rag.retrieve(token, top_k=3)
        assert nodes and token in ctx
    finally:
        await rag.neo4j.execute_query(f"MATCH (n:{rag.indexer.chunk_label}) DETACH DELETE n")
        await rag.neo4j.execute_query(f"MATCH (d:{rag.indexer.doc_label}) DETACH DELETE d")
        await Neo4jService.global_close()
        await VLLMClient.global_close()
