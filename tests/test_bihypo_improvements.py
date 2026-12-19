"""Unit tests for BiHypoRAG's core indexing, retrieval, strict error handling, and full-benchmark prep."""
import asyncio
import json
import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.config import RAGConfig
from core.vllm_client import VLLMClient
from data.prepare_benchmarks import prepare_dataset
from models.bihypo.chunker import extract_knowledge
from models.bihypo.graphrag import GraphRAG
from models.bihypo.text_utils import cosine_similarity, dedupe_preserve_order, normalize_term, sanitize_fulltext_query


# 1. Embedding cosine + RRF combined scoring (no cross-encoder reranker)
@pytest.mark.asyncio
async def test_combined_embedding_and_rrf_scoring(monkeypatch):
    monkeypatch.setattr(RAGConfig, "RERANK_FREE_ALPHA", 0.35)
    rag = GraphRAG(strategy="bihypo")

    candidates = [
        {"id": "c1", "title": "DocA", "text": "alpha", "rrf_score": 1.0, "vector_score": 0.4},
        {"id": "c2", "title": "DocB", "text": "beta", "rrf_score": 0.5, "vector_score": 0.9},
    ]
    ranked = await rag.retriever.score_candidates("test query", candidates, top_k=2)
    assert ranked[0]["id"] == "c2"
    assert ranked[0]["combined_score"] == pytest.approx(0.76)
    assert ranked[1]["combined_score"] == pytest.approx(0.61)


# 2. body_vector_index separation
@pytest.mark.asyncio
async def test_setup_index_uses_body_embedding_and_build_graph_separates(monkeypatch):
    monkeypatch.setattr(RAGConfig, "BODY_INDEX_SEPARATE", True)
    rag = GraphRAG(strategy="bihypo")
    queries = []

    async def fake_exec(q, params=None):
        queries.append((q, params))
        return []

    rag.neo4j.execute_query = fake_exec  # type: ignore[method-assign]
    await rag.setup_index()
    body_idx_queries = [q for q, _p in queries if rag.indexer.body_vector_index in q]
    assert body_idx_queries and "ON (n.body_embedding)" in body_idx_queries[0]

    rag.indexer._embed_sparse = AsyncMock(  # type: ignore[method-assign]
        side_effect=[[[1.0, 0.0]], [[0.0, 1.0]], [[0.5, 0.5]]]
    )
    knowledge = {
        "chunks": [{
            "text": "Inception was released in 2010.",
            "title": "Inception",
            "sent_id": 0,
            "q_minus": ["When was Inception released?"],
            "q_plus": ["Who directed the 2010 film Inception?"],
            "summary": "Release year.",
        }]
    }
    await rag.indexer.build_graph(knowledge, source="Inception.txt", document_filename="Inception.txt")
    item = rag.indexer._pending_batch[-1]["data"][0]  # noqa: SLF001
    assert "embedding" not in item
    assert "page" not in item
    assert item["body_embedding"] == [1.0, 0.0]
    assert item["q_minus_embedding"] == [0.0, 1.0]
    assert item["q_plus"] == ["Who directed the 2010 film Inception?"]

    # Legacy collapsed ablation mode
    monkeypatch.setattr(RAGConfig, "BODY_INDEX_SEPARATE", False)
    rag.indexer._embed_sparse = AsyncMock(  # type: ignore[method-assign]
        side_effect=[[[1.0, 0.0]], [[0.0, 1.0]], [[]]]
    )
    await rag.indexer.build_graph(knowledge, source="Inception.txt", document_filename="Inception.txt")
    collapsed_item = rag.indexer._pending_batch[-1]["data"][0]  # noqa: SLF001
    assert collapsed_item["body_embedding"] == [0.0, 1.0]


# 3. Directional HOP edges (Q+ -> Q- / body) without score thresholds
@pytest.mark.asyncio
async def test_directional_hop_edges_query_q_minus_and_body(monkeypatch):
    monkeypatch.setattr(RAGConfig, "HOP_TARGET", "q_minus_body")
    monkeypatch.setattr(RAGConfig, "HOP_LINK_LIMIT", 2)

    rag = GraphRAG(strategy="bihypo")
    rag.llm.get_embeddings = AsyncMock(return_value=[[0.9, 0.1]])

    queried_indexes = []

    async def fake_retry(query, params=None):
        _ = query
        idx = (params or {}).get("index", "")
        queried_indexes.append(idx)
        if idx == rag.indexer.q_minus_vector_index:
            return [{"id": "tgt_1", "text": "T1", "score": 0.88}, {"id": "tgt_3", "text": "T3", "score": 0.60}]
        if idx == rag.indexer.body_vector_index:
            return [{"id": "tgt_1", "text": "T1", "score": 0.80}, {"id": "tgt_2", "text": "T2", "score": 0.82}]
        return []

    rag.indexer.retry_query = fake_retry  # type: ignore[method-assign]
    edges = await rag.indexer._process_hop_wave(  # noqa: SLF001
        [{"id": "src_1", "source": "doc_a.txt", "q_plus": ["Who directed Inception?"], "q_plus_embed": [0.1, 0.9]}],
        asyncio.Semaphore(4),
    )

    rag.llm.get_embeddings.assert_awaited_once_with(["Who directed Inception?"], encoding_type="query")
    assert rag.indexer.q_minus_vector_index in queried_indexes
    assert rag.indexer.body_vector_index in queried_indexes
    assert edges == [{"src_id": "src_1", "tgt_id": "tgt_1", "score": 0.88}, {"src_id": "src_1", "tgt_id": "tgt_2", "score": 0.82}]


# 4. Fixed-window parallel chunking & text utilities
@pytest.mark.asyncio
async def test_fixed_window_parallel_chunking_and_text_utils(monkeypatch):
    monkeypatch.setattr(RAGConfig, "CHUNK_CACHE_ENABLED", False)
    monkeypatch.setattr(RAGConfig, "MAX_CHUNK_SENTENCES", 2)

    indexing_llm = MagicMock()
    indexing_llm.generate_json = AsyncMock(return_value={"summary": "S", "q_minus": ["Q-"], "q_plus": ["Q+"]})

    text = "Title: Doc\nSentence A1. Sentence A2. Sentence B1."
    knowledge = await extract_knowledge(indexing_llm=indexing_llm, content=text, source="doc.txt")
    assert len(knowledge["chunks"]) == 2
    assert "page" not in knowledge["chunks"][0]
    assert indexing_llm.generate_json.await_count == 2
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert normalize_term("Foo_Bar-Baz") == "foo bar baz"
    assert sanitize_fulltext_query("Apple+Inc:(2024)?") == "Apple Inc 2024"
    assert dedupe_preserve_order(["Who?", "who?", "When?"]) == ["Who?", "When?"]


# 5. Weighted offline HOP traversal + bidirectional NEXT + HOP_DECAY
@pytest.mark.asyncio
async def test_graph_search_weighted_bidirectional_and_hop_decay(monkeypatch):
    monkeypatch.setattr(RAGConfig, "HOP_DECAY", 0.85)
    monkeypatch.setattr(RAGConfig, "BIDIRECTIONAL_NEXT", True)
    monkeypatch.setattr(RAGConfig, "ENABLE_BRIDGE_EXPANSION", False)

    rag = GraphRAG(strategy="bihypo")
    cypher = rag.retriever._build_traversal_cypher()  # noqa: SLF001
    assert "-[r:NEXT|HOP]-" in cypher
    assert "ORDER BY edge_score DESC" in cypher

    rag.llm.get_embedding = AsyncMock(return_value=[1.0, 0.0])
    rag.retriever.retrieve = AsyncMock(  # type: ignore[method-assign]
        return_value=("seed", [{"id": "seed_1", "title": "Doc1", "sent_id": 0, "text": "S", "rrf_score": 1.0, "vector_score": 0.9, "combined_score": 0.9}])
    )

    class _FakeResult:
        def __init__(self, rows):
            self._iter = iter(rows)
        def __aiter__(self):
            return self
        async def __anext__(self):
            try:
                return next(self._iter)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    class _FakeSession:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False
        async def run(self, query, params=None):
            _ = query, params
            return _FakeResult([{
                "id": "hop_1", "title": "Doc2", "sent_id": 1, "text": "Hop",
                "source": "doc2.txt", "body_embedding": [1.0, 0.0], "src_id": "seed_1", "edge_score": 0.92, "edge_type": "HOP",
            }])

    rag.neo4j.driver = MagicMock()
    rag.neo4j.driver.session = MagicMock(return_value=_FakeSession())
    _, nodes = await rag.graph_search("query", depth=1, top_k=2)
    by_id = {n["id"]: n for n in nodes}
    assert by_id["hop_1"]["hop_depth"] == 1
    assert "body_embedding" not in by_id["hop_1"]
    assert by_id["hop_1"]["final_score"] == pytest.approx((0.65 * 1.0 + 0.35 * (0.9 * 0.92)) * 0.85)
    assert by_id["hop_1"]["final_score"] < by_id["seed_1"]["final_score"]
    assert rag.llm.get_embedding.await_count == 1

    hop_scored = await rag.retriever.score_candidates(
        "query",
        [{"id": "ortho", "title": "Doc3", "sent_id": 0, "text": "O", "body_embedding": [0.0, 1.0], "edge_score": 0.75}],
        top_k=1,
        query_embedding=[1.0, 0.0],
        score_decay=1.0,
        hop_depth=1,
    )
    assert hop_scored[0]["cos_score"] == pytest.approx(0.5)
    assert hop_scored[0]["norm_rrf_score"] == pytest.approx(0.75)


# 6. Single-pass parallel multi-channel retrieval & VLLMClient strict error handling + auth separation
@pytest.mark.asyncio
async def test_retrieve_single_pass_parallel_and_strict_error_handling(monkeypatch):
    monkeypatch.setattr(RAGConfig, "ENABLE_QUERY_REWRITE", True)
    monkeypatch.setattr(RAGConfig, "QUERY_REWRITE_COUNT", 1)
    monkeypatch.setattr(RAGConfig, "ABLATION_Q_MINUS", True)
    monkeypatch.setattr(RAGConfig, "ABLATION_Q_PLUS", True)
    monkeypatch.setattr(RAGConfig, "HYPO_CHANNEL_VARIANT", "full")

    rag = GraphRAG(strategy="bihypo")
    rag.retriever.rewrite_query = AsyncMock(return_value=["rewritten"])  # type: ignore[method-assign]
    rag.llm.get_embeddings = AsyncMock(return_value=[[1.0, 0.0], [0.8, 0.2]])
    calls = []

    async def fake_hybrid(query_text, limit, channel="body", query_embedding=None):
        _ = limit
        calls.append((query_text, channel, query_embedding))
        return [{"id": f"{channel}_{query_text[:3]}", "title": "D", "sent_id": 0, "text": "t", "rrf_score": 1.0, "vector_score": 0.8}]

    rag.retriever.hybrid_candidates = fake_hybrid  # type: ignore[method-assign]
    _, nodes = await rag.retrieve("original", top_k=3)
    assert len(calls) == 6
    assert {c[1] for c in calls} == {"q_minus", "body", "q_plus"}
    assert nodes

    monkeypatch.setattr(RAGConfig, "VLLM_URL", "http://llm.example.test/v1")
    monkeypatch.setattr(RAGConfig, "VLLM_EMBED_URL", "http://embed.example.test/v1")
    monkeypatch.setattr(RAGConfig, "VLLM_API_KEY", "sk-gen-example")
    monkeypatch.setattr(RAGConfig, "VLLM_EMBED_API_KEY", "EMPTY")
    VLLMClient._client_cache.clear()
    client = VLLMClient(model_name="gpt-4o-mini")
    assert client.client.api_key == "sk-gen-example"
    assert client.embed_client.api_key == "EMPTY"

    bad_resp = MagicMock()
    bad_resp.choices = [MagicMock(message=MagicMock(content="not json"))]
    client.client.chat.completions.create = AsyncMock(return_value=bad_resp)  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="generate_json failed"):
        await client.generate_json([{"role": "user", "content": "hi"}], max_retries=1)
    VLLMClient._client_cache.clear()


# 7. Synthesis runs directly without heuristic cutoffs or answer prefixes
@pytest.mark.asyncio
async def test_synthesis_runs_directly_when_context_present(monkeypatch):
    rag = GraphRAG(strategy="bihypo")
    rag.llm = MagicMock()
    rag.llm.generate_response = AsyncMock(return_value="Alice")
    rag.graph_search = AsyncMock(  # type: ignore[method-assign]
        return_value=("ctx", [{"title": "Doc", "sent_id": 0, "text": "Alice", "combined_score": 0.10}])
    )
    monkeypatch.setattr(RAGConfig, "GRAPH_HOP_DEPTH", 1)

    ans, _, trace = await rag.run_workflow("Who founded X?")
    assert ans == "Alice"
    assert len(trace) == 2
    rag.llm.generate_response.assert_awaited_once()


# 8. Baselines 2560-dim unification & full-split 3-benchmark prep (no subsampling)
@pytest.mark.asyncio
async def test_baselines_2560_and_full_benchmark_prep(tmp_path, monkeypatch):
    assert RAGConfig.EMBEDDING_DIMENSIONS == 2560

    fake_hop_ret = types.ModuleType("HopRetriever")
    fake_hop_ret.HopRetriever = lambda **_kw: MagicMock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "HopRetriever", fake_hop_ret)
    monkeypatch.setitem(sys.modules, "tool", types.ModuleType("tool"))

    from models.hoprag.hoprag_adapter import HopRAGAdapter
    hop = HopRAGAdapter(model_id="local", corpus_tag="unit")
    hop._run_official_retrieval = AsyncMock(return_value=["c1", "c2"])  # type: ignore[method-assign]
    hop._lookup_nodes_by_text = AsyncMock(return_value=[{"id": 1, "title": "D1", "text": "c1", "sent_id": 0}])  # type: ignore[method-assign]
    _, nodes = await hop.retrieve("q", top_k=1)
    assert len(nodes) == 1

    musique_raw = tmp_path / "musique.jsonl"
    rows = [
        {
            "id": "2hop__1",
            "question": "Who founded X?",
            "answer": "Alice",
            "paragraphs": [
                {"title": "Doc1", "paragraph_text": "X was built by Y.", "is_supporting": True},
                {"title": "Doc2", "paragraph_text": "Y was founded by Alice.", "is_supporting": True},
            ],
        },
        {
            "id": "2hop__2",
            "question": "Where is Z?",
            "answer": "Seoul",
            "paragraphs": [
                {"title": "Doc3", "paragraph_text": "Z is located in Seoul.", "is_supporting": True},
            ],
        },
    ]
    musique_raw.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    cdir, qpath = prepare_dataset("musique", tmp_path / "out", input_file=musique_raw)
    assert len(list(cdir.glob("*.txt"))) == 3
    loaded = json.loads(qpath.read_text(encoding="utf-8"))
    assert len(loaded) == 2
    assert loaded[0]["supporting_docs"] == ["Doc1", "Doc2"]
    assert loaded[0]["ground_truth"] == "Alice"


# 9. HuggingFace Parquet dict-format normalization (HotpotQA & 2WikiMultiHopQA)
def test_hf_parquet_dict_and_list_normalization(tmp_path):
    from data.prepare_benchmarks import normalize_hotpot_or_2wiki

    hf_records = [{
        "id": "hp_1",
        "question": "Who directed the film starring Alice?",
        "answer": "Bob",
        "type": "bridge",
        "supporting_facts": {"title": ["Film A", "Alice Bio"], "sent_id": [0, 1]},
        "context": {
            "title": ["Film A", "Alice Bio"],
            "sentences": [
                ["Film A stars Alice.", "It came out in 2020."],
                ["Alice was born in 1990.", "Bob directed Alice in Film A."],
            ],
        },
    }]
    corpus, queries = normalize_hotpot_or_2wiki(hf_records, "hotpotqa")
    assert set(corpus.keys()) == {"Film A", "Alice Bio"}
    assert queries[0]["supporting_docs"] == ["Film A", "Alice Bio"]
    assert queries[0]["supporting_facts"] == ["Film A stars Alice.", "Bob directed Alice in Film A."]

    # Parquet file input roundtrip
    import pandas as pd
    pq_path = tmp_path / "hotpot.parquet"
    pd.DataFrame(hf_records).to_parquet(pq_path, index=False)
    cdir, qpath = prepare_dataset("hotpotqa", tmp_path / "pq_out", input_file=pq_path)
    assert len(list(cdir.glob("*.txt"))) == 2
    assert json.loads(qpath.read_text(encoding="utf-8"))[0]["ground_truth"] == "Bob"


# 10. Benchmark checkpoint/resume & RAGConfig snapshot
@pytest.mark.asyncio
async def test_benchmark_checkpoint_resume_and_config_snapshot(tmp_path, monkeypatch):
    from cli import benchmark as bench_mod

    queries_file = tmp_path / "queries.json"
    queries_file.write_text(json.dumps([
        {"id": "q1", "dataset": "musique", "question_type": "2hop", "query": "Q1?", "ground_truth": "A1", "supporting_docs": ["D1"], "supporting_facts": []},
        {"id": "q2", "dataset": "musique", "question_type": "2hop", "query": "Q2?", "ground_truth": "A2", "supporting_docs": ["D2"], "supporting_facts": []},
    ]), encoding="utf-8")

    run_dir = tmp_path / "out" / "bihypo" / "unit"
    run_dir.mkdir(parents=True, exist_ok=True)
    ck_file = run_dir / "bihypo_unit.checkpoint.jsonl"
    ck_file.write_text(json.dumps({
        "id": "q1", "query": "Q1?", "question_type": "2hop", "answer": "A1", "ground_truth": "A1",
        "supporting_docs": ["D1"], "retrieved_sources": [{"doc": "D1", "text": "x", "sent_id": 0}],
        "interaction_trace": [], "latency": 0.5, "exact_match": 1.0, "contains_match": 1.0,
        "f1": 1.0, "precision": 1.0, "recall": 1.0, "rouge_l": 1.0, "abstained": 0.0,
        "answer_attempted": 1.0, "sp_f1": 1.0, "recall@10": 1.0, "mrr@10": 1.0, "ndcg@10": 1.0,
    }) + "\n", encoding="utf-8")

    called_queries = []

    class _FakeEngine:
        async def run_workflow(self, query, _history):
            called_queries.append(query)
            return "A2", [{"doc": "D2", "text": "y", "sent_id": 0}], [{"step": "synthesis"}]

    monkeypatch.setattr(bench_mod, "_build_engine", lambda *_a, **_kw: _FakeEngine())
    summary = await bench_mod.run_benchmark(
        queries_file=str(queries_file),
        strategy="bihypo",
        model_id="local",
        corpus_tag="unit",
        output_dir=tmp_path / "out",
    )
    assert called_queries == ["Q2?"]
    assert summary["queries_count"] == 2
    assert [d["id"] for d in summary["details"]] == ["q1", "q2"]
    assert summary["config"]["EMBEDDING_DIMENSIONS"] == 2560


# 11. Transient API retry & NaiveRAG fair chunking/prompting
@pytest.mark.asyncio
async def test_vllm_transient_retry_and_naive_fairness(monkeypatch):
    import httpx
    import openai

    monkeypatch.setattr(RAGConfig, "LLM_MAX_RETRIES", 3)
    monkeypatch.setattr(RAGConfig, "LLM_RETRY_DELAY", 0.0)
    monkeypatch.setattr(RAGConfig, "VLLM_URL", "http://llm.example.test/v1")
    monkeypatch.setattr(RAGConfig, "VLLM_EMBED_URL", "http://embed.example.test/v1")

    client = VLLMClient()
    req = httpx.Request("POST", "http://llm.example.test/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    attempts = {"n": 0}

    async def flaky_call():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise openai.RateLimitError("rate limited", response=resp, body=None)
        return "ok"

    out = await client._retry_transient(flaky_call)  # noqa: SLF001
    assert out == "ok"
    assert attempts["n"] == 3

    from models.naive.naive_rag import NaiveRAG
    from utils.prompts import ANSWER_SYNTHESIS_TEMPLATE

    monkeypatch.setattr(RAGConfig, "MAX_CHUNK_SENTENCES", 2)
    naive = NaiveRAG(corpus_tag="unit")
    naive.setup_index = AsyncMock()  # type: ignore[method-assign]
    naive.vllm.get_embeddings = AsyncMock(return_value=[[1.0, 0.0], [0.0, 1.0]])  # type: ignore[method-assign]

    class _FakeSession:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False
        async def run(self, query, batch=None):
            _ = query, batch

    naive.neo4j.driver = MagicMock()
    naive.neo4j.driver.session = MagicMock(return_value=_FakeSession())
    await naive.index_document("doc.txt", "Title: T\nSent one. Sent two. Sent three.")
    sent_chunks = naive.vllm.get_embeddings.call_args[0][0]
    assert sent_chunks == ["Sent one. Sent two.", "Sent three."]

    naive.retrieve = AsyncMock(return_value=("ctx", [{"title": "T", "text": "x", "sent_id": 0}]))  # type: ignore[method-assign]
    naive.vllm.generate_response = AsyncMock(return_value="Bob")  # type: ignore[method-assign]
    ans, _, _ = await naive.run_workflow("Who?")
    assert ans == "Bob"
    used_prompt = naive.vllm.generate_response.call_args[0][0][0]["content"]
    assert used_prompt == ANSWER_SYNTHESIS_TEMPLATE.format(context="ctx", query="Who?")


# 12. MuSiQue answer_aliases & hashed doc-title normalization across baselines
def test_answer_aliases_and_doc_title_extraction(tmp_path):
    from data.prepare_benchmarks import _safe_filename
    from models.hoprag.official_indexer import _extract_doc_title
    from utils.metrics import _normalize_doc_key, evaluate_qa_response

    metrics = evaluate_qa_response(
        response="New York City",
        ground_truth="NYC",
        retrieved_sources=[{"doc": _safe_filename("Grant's First Stand"), "text": "info"}],
        supporting_docs=["Grant's First Stand"],
        answer_aliases=["New York City", "Big Apple"],
    )
    assert metrics["exact_match"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["rouge_l"] == 1.0
    assert metrics["recall@10"] == 1.0
    assert _normalize_doc_key(_safe_filename("Grant's First Stand")) == "grantsfirststand"

    doc_file = tmp_path / _safe_filename("Grant's First Stand")
    doc_file.write_text("Title: Grant's First Stand\nBody sentence.\n", encoding="utf-8")
    assert _extract_doc_title(doc_file) == "Grant's First Stand"


# 13. MS-GraphRAG extracts Title from documents.parquet text
def test_ms_graphrag_extracts_title_from_documents_parquet(tmp_path, monkeypatch):
    import pandas as pd
    import models.ms_graphrag.official_indexer as ms_idx
    from models.ms_graphrag.ms_adapter import MSGraphRAGAdapter

    monkeypatch.setattr(ms_idx, "_OUTPUT_ROOT", tmp_path)
    adapter = MSGraphRAGAdapter(corpus_tag="unit")
    empty_df = pd.DataFrame()
    docs_df = pd.DataFrame([
        {"id": "d1", "title": "Grants_First_Stand__faee0f3a.txt", "text": "Title: Grant's First Stand\nSome body."},
        {"id": "d2", "title": "Plain_Doc__1234abcd.txt", "text": "No prefix header here."},
    ])
    table_map = {
        "entities": empty_df,
        "communities": empty_df,
        "community_reports": empty_df,
        "text_units": empty_df,
        "relationships": empty_df,
        "documents": docs_df,
    }
    adapter._read_parquet = lambda name: table_map[name]  # type: ignore[method-assign]
    adapter._ensure_loaded()  # noqa: SLF001
    assert adapter._doc_id_to_title == {  # noqa: SLF001
        "d1": "Grant's First Stand",
        "d2": "Plain_Doc",
    }


# 14. Batched Neo4j _flush_unlocked across multiple documents
@pytest.mark.asyncio
async def test_batched_flush_unlocked_merges_multiple_docs():
    rag = GraphRAG(strategy="bihypo", corpus_tag="unit")
    executed = []

    async def fake_retry(query, params=None):
        executed.append((query, params))
        return []

    rag.indexer.retry_query = fake_retry  # type: ignore[method-assign]
    rag.indexer._pending_batch = [  # noqa: SLF001
        {
            "doc_id": "doc1.txt",
            "data": [
                {"id": "c1", "text": "A", "source": "doc1.txt", "title": "T1", "sent_id": 0, "body_embedding": [1.0], "q_minus_embedding": None, "q_plus_embedding": None, "q_minus_text": "", "q_plus_text": "", "chunk_summary": ""},
                {"id": "c2", "text": "B", "source": "doc1.txt", "title": "T1", "sent_id": 1, "body_embedding": [1.0], "q_minus_embedding": None, "q_plus_embedding": None, "q_minus_text": "", "q_plus_text": "", "chunk_summary": ""},
            ],
        },
        {
            "doc_id": "doc2.txt",
            "data": [
                {"id": "c3", "text": "C", "source": "doc2.txt", "title": "T2", "sent_id": 0, "body_embedding": [1.0], "q_minus_embedding": None, "q_plus_embedding": None, "q_minus_text": "", "q_plus_text": "", "chunk_summary": ""},
            ],
        },
    ]
    await rag.flush_graph_batch()
    assert len(executed) == 2
    assert len(executed[0][1]["chunks"]) == 3
    assert executed[1][1]["pairs"] == [{"src_id": "c1", "tgt_id": "c2"}]


# 15. HopRAG indexer JSON key validation, retry & case-insensitive recovery
def test_hoprag_json_key_validation_and_recovery(monkeypatch):
    from core.config import RAGConfig
    from models.hoprag.official_indexer import _install_openai_patches

    fake_tool = types.ModuleType("tool")
    calls: list[list[dict]] = []

    def fake_orig(messages, return_json=True, model=None, max_tokens=4096, keys=None):
        _ = return_json, model, max_tokens, keys
        calls.append(messages)
        payload = messages[0]["content"]
        if payload == "RECOVER_ON_RETRY" and len(calls) >= 2:
            reply = '{"title": "RetriedTitle"}'
        else:
            reply = payload
        return (messages + [{"role": "assistant", "content": reply}],)

    fake_tool._get_chat_completion = fake_orig  # type: ignore[attr-defined]
    fake_tool.txt2obj = json.loads  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tool", fake_tool)
    monkeypatch.setattr(RAGConfig, "RETRY_COUNT", 3)

    _install_openai_patches()
    val, _hist = fake_tool._get_chat_completion(
        [{"role": "user", "content": '```json\n{"title": "Recovered"}\n```'}],
        keys=["Title"],
    )
    assert val == "Recovered"

    calls.clear()
    val2, hist2 = fake_tool._get_chat_completion(
        [{"role": "user", "content": "RECOVER_ON_RETRY"}],
        keys=["Title"],
    )
    assert val2 == "RetriedTitle"
    assert len(calls) == 2
    assert "Output ONLY one valid JSON object" in calls[1][-1]["content"]
    assert hist2[-1]["content"] == '{"title": "RetriedTitle"}'

    calls.clear()
    with pytest.raises(ValueError, match="missing required keys"):
        fake_tool._get_chat_completion([{"role": "user", "content": "{}"}], keys=["Title"])
    assert len(calls) == 3


# 16. HopRAGAdapter._run_coro_sync reuses running main event loop without extra loop/client entries
@pytest.mark.asyncio
async def test_hoprag_run_coro_sync_reuses_main_loop():
    from models.hoprag.hoprag_adapter import _run_coro_sync

    main_loop = asyncio.get_running_loop()

    async def capture_loop_id():
        return id(asyncio.get_running_loop())

    def worker():
        return _run_coro_sync(capture_loop_id(), loop=main_loop)

    observed_loop_id = await asyncio.to_thread(worker)
    assert observed_loop_id == id(main_loop)


# 17. HopRAGAdapter parameterizes dense vector Cypher queries (no literal vector in query string)
def test_hoprag_parameterized_dense_retrieve(monkeypatch):
    from models.hoprag.hoprag_adapter import HopRAGAdapter

    class _FakeHopRetriever:
        def __init__(self, **_kw):
            self.calls = []
            self.driver = MagicMock()

    fake_hop_ret = types.ModuleType("HopRetriever")
    fake_hop_ret.HopRetriever = _FakeHopRetriever  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "HopRetriever", fake_hop_ret)
    monkeypatch.setitem(sys.modules, "tool", types.ModuleType("tool"))

    adapter = HopRAGAdapter(model_id="local", corpus_tag="unit")
    recorded = []

    class _FakeSess:
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            pass
        def run(self, cypher, params=None):
            recorded.append((cypher, params))
            return [{"dense_node": {"text": "chunk A"}, "dense_score": 0.9}]

    adapter._retriever.driver.session = lambda: _FakeSess()  # noqa: SLF001
    out = adapter._retriever.dense_retrieve_node([0.1, 0.2, 0.3], {})  # noqa: SLF001
    assert out == [({"text": "chunk A"}, 0.9)]
    cypher, params = recorded[0]
    assert "$embedding" in cypher and "$index" in cypher
    assert "0.1" not in cypher
    assert params == {"index": "HO_unit_node_dense_idx", "embedding": [0.1, 0.2, 0.3]}


# 18. Evidence-grounded bridge expansion fuses Pass-1 + max Pass-2, expands NEXT window, and supports early stop
@pytest.mark.asyncio
async def test_bridge_graph_search_fuses_pass1_and_max_pass2_and_early_stops(monkeypatch):
    monkeypatch.setattr(RAGConfig, "ENABLE_BRIDGE_EXPANSION", True)
    monkeypatch.setattr(RAGConfig, "NEXT_CONTEXT_WINDOW", 1)
    monkeypatch.setattr(RAGConfig, "BRIDGE_CONTEXT_TOP_K", 2)
    monkeypatch.setattr(RAGConfig, "BRIDGE_QUERY_COUNT", 2)
    monkeypatch.setattr(RAGConfig, "BRIDGE_FOLLOWUP_WEIGHT", 0.85)
    monkeypatch.setattr(RAGConfig, "BRIDGE_RRF_K", 20)

    rag = GraphRAG(strategy="bihypo")

    async def fake_graph_search(q, depth=1, top_k=10):
        _ = depth, top_k
        if q == "initial multi-hop query":
            return "", [
                {"id": "a0", "title": "DocA", "sent_id": 0, "text": "A0"},
                {"id": "a1", "title": "DocA", "sent_id": 1, "text": "A1"},
                {"id": "b0", "title": "DocB", "sent_id": 0, "text": "B0"},
            ]
        return "", [{"id": "c0", "title": "DocC", "sent_id": 0, "text": "C0"}]

    rag.retriever.graph_search = fake_graph_search  # type: ignore[method-assign]
    rag.llm.generate_json = AsyncMock(return_value={"follow_up_queries": ["Who founded entity X?"]})  # type: ignore[method-assign]

    class _FakeRes:
        def __init__(self, rows):
            self._iter = iter(rows)
        def __aiter__(self):
            return self
        async def __anext__(self):
            try:
                return next(self._iter)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    class _FakeSess:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_a):
            return False
        async def run(self, _cypher, params=None):
            titles = (params or {}).get("titles", [])
            rows = []
            if "DocA" in titles:
                rows.extend([
                    {"title": "DocA", "sent_id": 0, "text": "A0"},
                    {"title": "DocA", "sent_id": 1, "text": "A1"},
                    {"title": "DocA", "sent_id": 2, "text": "A2"},
                ])
            return _FakeRes(rows)

    rag.neo4j.driver = MagicMock()
    rag.neo4j.driver.session = MagicMock(return_value=_FakeSess())

    _, nodes = await rag.graph_search("initial multi-hop query", depth=1, top_k=3)
    assert [n["title"] for n in nodes] == ["DocA", "DocB", "DocC"]
    assert nodes[0]["text"] == "A0 A1"

    rag.llm.generate_json = AsyncMock(return_value={"follow_up_queries": []})  # type: ignore[method-assign]
    _, early_nodes = await rag.graph_search("initial multi-hop query", depth=1, top_k=3)
    assert [n["title"] for n in early_nodes] == ["DocA", "DocB"]


# 19. HopRAG indexer caches OpenAI client per (base_url, api_key) to avoid FD exhaustion
def test_hoprag_indexer_caches_openai_client(monkeypatch):
    from models.hoprag.official_indexer import _install_openai_patches

    fake_tool = types.ModuleType("tool")
    fake_tool._get_chat_completion = lambda *a, **kw: ("ok", [])  # type: ignore[attr-defined]
    fake_tool.txt2obj = json.loads  # type: ignore[attr-defined]
    fake_tool.OpenAI = lambda **_kw: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tool", fake_tool)

    _install_openai_patches()
    c1 = fake_tool.OpenAI(api_key="k1", base_url="http://llm.example.test/v1")
    c2 = fake_tool.OpenAI(api_key="k1", base_url="http://llm.example.test/v1")
    c3 = fake_tool.OpenAI(api_key="k2", base_url="http://llm.example.test/v1")
    assert c1 is c2
    assert c1 is not c3


# 20. HopRAG Stage 2 streaming edge builder keeps exact top-1/cross-doc top-2 in float32
def test_hoprag_edges_via_chunked_topk_equivalence():
    import numpy as np
    from models.hoprag.official_indexer import _edges_via_chunked_topk

    node2q = {
        # Node 1 (docA): pending p_q1 best matches Node 1 itself (self-loop must skip) or Node 2 (docA, sim=0.9) and Node 3 (docB, sim=0.8), Node 4 (docC, sim=0.6)
        (1, "docA"): {
            "pending": [("p_q1", {"alpha"}, [1.0, 0.0, 0.0])],
            "answerable": [("a_q1_unused", {"zz"}, [1.0, 0.0, 0.0])],
        },
        (2, "docA"): {
            "answerable": [("a_q2", {"alpha"}, [0.9, 0.4, 0.0])],
        },
        (3, "docB"): {
            "answerable": [("a_q3", {"beta"}, [0.8, 0.6, 0.0])],
        },
        (4, "docC"): {
            "answerable": [("a_q4", {"gamma"}, [0.6, 0.8, 0.0])],
        },
    }
    edges_df, a2c_df = _edges_via_chunked_topk(node2q, {}, top_k=4, chunk_size=1)
    pairs = list(zip(edges_df["node_id_x"].tolist(), edges_df["node_id_y"].tolist(), strict=True))
    # No self-loop (1, 1); best overall (1, 2) plus cross-doc top-2 (1, 3) and (1, 4)
    assert (1, 1) not in pairs
    assert pairs == [(1, 2), (1, 3), (1, 4)]
    assert edges_df["embedding_x"].iloc[0].dtype == np.float32
    # a_q1_unused is the only answerable question not referenced in used_q
    assert a2c_df["question"].tolist() == ["a_q1_unused"]
    assert a2c_df["embedding"].iloc[0].dtype == np.float32


# 21. HopRAG Stage 2 streaming node insertion batches across docs and compacts embeddings
def test_hoprag_stage2_streaming_batches_across_docs(tmp_path, monkeypatch):
    import pickle
    import types
    import numpy as np
    from core.config import RAGConfig
    from models.hoprag.official_indexer import _run_stage2_streaming

    per_doc_dir = tmp_path / "cache_docs"
    staged_input = tmp_path / "staged"
    per_doc_dir.mkdir()
    staged_input.mkdir()

    doc_names = ["Doc_A__1.txt", "Doc_B__2.txt", "Doc_C__3.txt"]
    for idx, name in enumerate(doc_names, start=1):
        (staged_input / name).write_text(f"Document {name}\nBody", encoding="utf-8")
        local_n2q = {
            (idx, name): (
                {"text": f"text {idx}", "keywords": ["k"], "embed": [float(idx), 0.0]},
                {"answerable": [(f"aq{idx}", {"k"}, [float(idx), 0.0])]},
            )
        }
        with open(per_doc_dir / f"{name}.pkl", "wb") as fh:
            pickle.dump(({}, local_n2q), fh)

    monkeypatch.setattr(RAGConfig, "HOPRAG_NODE_BATCH", 2)

    recorded_batches: list[list[dict]] = []
    next_id = 100

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def run(self, cypher, params=None):
            nonlocal next_id
            assert "source: row.source" in cypher
            rows = (params or {}).get("rows", [])
            recorded_batches.append(list(rows))
            out = []
            for _ in rows:
                out.append((next_id,))
                next_id += 1
            return out

    class _FakeDriver:
        def session(self):
            return _FakeSession()

    created_args: list[tuple[dict, dict]] = []
    fake_builder = types.SimpleNamespace(
        driver=_FakeDriver(),
        label="HO_test",
        create_edge=lambda n2q, doc2nodes: created_args.append((n2q, doc2nodes)),
    )
    fake_cfg = types.SimpleNamespace(neo4j_url="", neo4j_user="", neo4j_password="", neo4j_dbname="neo4j")

    _run_stage2_streaming(fake_builder, per_doc_dir, staged_input, doc_names, fake_cfg)

    # 3 docs batched with batch_size=2 -> 2 Neo4j UNWIND calls instead of 3, each containing source
    assert [len(b) for b in recorded_batches] == [2, 1]
    assert all("source" in row for b in recorded_batches for row in b)
    assert len(created_args) == 1
    corpus_n2q, _ = created_args[0]
    first_qd = next(iter(corpus_n2q.values()))
    assert first_qd["answerable"][0][2].dtype == np.float32


# 22. Post-hoc k-partition aligns queries by ID and uses exact Student's t 95% CI
def test_kfold_id_aligned_and_student_t_ci():
    import math
    from scripts.kfold_analysis import _fold_stats, _t_critical_95

    assert _t_critical_95(4) == pytest.approx(2.776445, rel=1e-4)
    assert _t_critical_95(1) == pytest.approx(12.706205, rel=1e-4)

    rows = [
        {"id": f"q{i:02d}", "query": f"query {i}", "exact_match": float(i % 2)}
        for i in range(10)
    ]
    reversed_rows = list(reversed(rows))

    s1 = _fold_stats(rows, k=5, seed=42)["exact_match"]
    s2 = _fold_stats(reversed_rows, k=5, seed=42)["exact_match"]
    assert s1["fold_means"] == s2["fold_means"]
    assert s1["ci95_low"] == pytest.approx(s2["ci95_low"])
    assert s1["ci95_high"] == pytest.approx(s2["ci95_high"])
    expected_margin = 2.776445 * s1["std"] / math.sqrt(5)
    assert (s1["ci95_high"] - s1["mean"]) == pytest.approx(expected_margin, rel=1e-3)


# 23. Paired bootstrap computes two-sided p-value and Bonferroni correction
def test_paired_bootstrap_pvalue_and_bonferroni(tmp_path):
    import json
    import sys
    import numpy as np
    from scripts.paired_bootstrap import _bootstrap, main as boot_main

    rng = np.random.default_rng(42)
    pos = _bootstrap(np.full(200, 0.5, dtype=float), rng)
    assert 0.0 < pos["p_value"] < 0.001
    assert pos["significant"] is True

    zero = _bootstrap(np.tile([-0.1, 0.1], 100), rng)
    assert zero["p_value"] > 0.05
    assert zero["significant"] is False

    bh_file = tmp_path / "bh.json"
    b1_file = tmp_path / "b1.json"
    b2_file = tmp_path / "b2.json"
    out_dir = tmp_path / "out"

    ids = [f"id_{i}" for i in range(60)]
    bh_file.write_text(
        json.dumps({"strategy": "bihypo", "details": [{"id": qid, "exact_match": 1.0 if i % 2 == 0 else 0.0} for i, qid in enumerate(ids)]}),
        encoding="utf-8",
    )
    b1_file.write_text(
        json.dumps({"strategy": "naive", "details": [{"id": qid, "exact_match": 0.0} for qid in ids]}),
        encoding="utf-8",
    )
    b2_file.write_text(
        json.dumps({"strategy": "hoprag", "details": [{"id": qid, "exact_match": 1.0 if i % 2 == 0 else 0.0} for i, qid in enumerate(ids)]}),
        encoding="utf-8",
    )

    old_argv = sys.argv
    try:
        sys.argv = [
            "paired_bootstrap.py",
            "--bihypo", str(bh_file),
            "--baselines", str(b1_file), str(b2_file),
            "--out-dir", str(out_dir),
            "--metrics", "exact_match",
        ]
        boot_main()
    finally:
        sys.argv = old_argv

    res = json.loads((out_dir / "paired_bootstrap.json").read_text(encoding="utf-8"))["results"]["exact_match"]
    assert res["naive"]["n_comparisons"] == 2
    assert res["naive"]["p_bonferroni"] == pytest.approx(min(1.0, res["naive"]["p_value"] * 2))
    assert res["naive"]["significant_bonferroni"] is True
    assert res["hoprag"]["p_bonferroni"] == pytest.approx(min(1.0, res["hoprag"]["p_value"] * 2))
    assert res["hoprag"]["significant_bonferroni"] is False


# 24. MS-GraphRAG adapter caches LocalSearch engine once across queries
@pytest.mark.asyncio
async def test_ms_graphrag_caches_local_search_engine_across_queries(tmp_path, monkeypatch):
    import sys
    import types
    import pandas as pd
    import models.ms_graphrag.official_indexer as ms_idx
    from models.ms_graphrag.ms_adapter import MSGraphRAGAdapter

    monkeypatch.setattr(ms_idx, "_OUTPUT_ROOT", tmp_path)
    adapter = MSGraphRAGAdapter(corpus_tag="unit_cache")

    docs_df = pd.DataFrame([{"id": "d1", "title": "Doc_1__abcd1234.txt", "text": "Title: Doc One\nBody"}])
    tu_df = pd.DataFrame([{"human_readable_id": 7, "document_id": "d1"}])
    empty_df = pd.DataFrame()
    table_map = {
        "entities": empty_df,
        "communities": empty_df,
        "community_reports": empty_df,
        "text_units": tu_df,
        "relationships": empty_df,
        "documents": docs_df,
    }
    adapter._read_parquet = lambda name: table_map[name]  # type: ignore[method-assign]

    build_calls = 0
    captured_prompts: list[str] = []
    search_queries: list[str] = []

    class _FakeEngine:
        async def search(self, query: str):
            search_queries.append(query)
            return types.SimpleNamespace(
                response=f"answer:{query}",
                context_data={"sources": pd.DataFrame([{"id": "7", "text": "ctx text"}])},
            )

    def fake_get_engine(**kw):
        nonlocal build_calls
        build_calls += 1
        captured_prompts.append(kw["system_prompt"])
        return _FakeEngine()

    fake_modules = {
        "graphrag": types.ModuleType("graphrag"),
        "graphrag.config": types.ModuleType("graphrag.config"),
        "graphrag.config.embeddings": types.SimpleNamespace(entity_description_embedding="ent_desc"),
        "graphrag.logger": types.ModuleType("graphrag.logger"),
        "graphrag.logger.standard_logging": types.SimpleNamespace(init_loggers=lambda **_kw: None),
        "graphrag.query": types.ModuleType("graphrag.query"),
        "graphrag.query.factory": types.SimpleNamespace(get_local_search_engine=fake_get_engine),
        "graphrag.query.indexer_adapters": types.SimpleNamespace(
            read_indexer_entities=lambda *a: [],
            read_indexer_relationships=lambda *a: [],
            read_indexer_reports=lambda *a: [],
            read_indexer_text_units=lambda *a: [],
        ),
        "graphrag.utils": types.ModuleType("graphrag.utils"),
        "graphrag.utils.api": types.SimpleNamespace(
            get_embedding_store=lambda **_kw: object(),
        ),
    }
    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    from utils.prompts import MS_GRAPHRAG_LOCAL_SYSTEM_PROMPT

    ans1, src1, _ = await adapter.local_search("q1")
    ans2, src2, _ = await adapter.local_search("q2")

    assert build_calls == 1
    assert captured_prompts == [MS_GRAPHRAG_LOCAL_SYSTEM_PROMPT]
    formatted = captured_prompts[0].format(context_data="tbl", response_type="single concise answer")
    assert "Output ONLY the short, direct answer" in formatted
    assert "without full-sentence explanation" in formatted
    assert "[Data: ...] citations" in formatted
    assert search_queries == ["q1", "q2"]
    assert ans1 == "answer:q1" and ans2 == "answer:q2"
    assert src1[0]["doc"] == "Doc One" and src2[0]["doc"] == "Doc One"


# 25. Bridge expansion with GRAPH_HOP_DEPTH=0 calls retrieve() instead of graph_search() (Base + Bridge control)
@pytest.mark.asyncio
async def test_bridge_expansion_without_graph_uses_retrieve(monkeypatch):
    monkeypatch.setattr(RAGConfig, "GRAPH_HOP_DEPTH", 0)
    monkeypatch.setattr(RAGConfig, "ENABLE_BRIDGE_EXPANSION", True)
    monkeypatch.setattr(RAGConfig, "NEXT_CONTEXT_WINDOW", 0)

    rag = GraphRAG(strategy="bihypo")
    retrieve_calls: list[str] = []
    graph_calls: list[str] = []

    async def fake_retrieve(query: str, top_k: int = 10, query_embedding=None):
        _ = top_k, query_embedding
        retrieve_calls.append(query)
        return "ctx", [{"id": f"id_{len(retrieve_calls)}", "title": f"Doc_{len(retrieve_calls)}", "sent_id": 0, "text": "body"}]

    async def fake_graph_search(query: str, depth: int = 1, top_k: int = 10):
        _ = depth, top_k
        graph_calls.append(query)
        return "gctx", []

    rag.retriever.retrieve = fake_retrieve  # type: ignore[method-assign]
    rag.retriever.graph_search = fake_graph_search  # type: ignore[method-assign]
    rag.retriever._generate_bridge_queries = AsyncMock(return_value=["follow up q"])  # type: ignore[method-assign]
    rag.llm.generate_response = AsyncMock(return_value="final answer")

    ans, _sources, _trace = await rag.run_workflow("root query")
    assert ans == "final answer"
    assert retrieve_calls == ["root query", "follow up q"]
    assert graph_calls == []


# 26. Body kNN HOP edges (HOP_TARGET=body) use body_vector_index without query-mode embeddings
@pytest.mark.asyncio
async def test_body_knn_hop_edges_without_q_plus(monkeypatch):
    monkeypatch.setattr(RAGConfig, "HOP_TARGET", "body")
    monkeypatch.setattr(RAGConfig, "ABLATION_Q_PLUS", False)
    monkeypatch.setattr(RAGConfig, "HOP_LINK_LIMIT", 2)

    rag = GraphRAG(strategy="bihypo")
    rag.indexer.wait_for_indexes_online = AsyncMock()  # type: ignore[method-assign]
    rag.llm.get_embeddings = AsyncMock()

    seen_indexes: list[str] = []
    inserted_edges: list[dict] = []

    async def fake_retry(query: str, params=None):
        p = params or {}
        if "MATCH (c:" in query:
            if p.get("skip", 0) == 0:
                return [{"id": "c1", "source": "doc1.txt", "body_embed": [1.0, 0.0]}]
            return []
        if "db.index.vector.queryNodes" in query:
            seen_indexes.append(p["index"])
            return [{"id": "c2", "text": "T2", "score": 0.91}, {"id": "c3", "text": "T3", "score": 0.77}]
        if "MERGE (src)-[r:HOP]->(tgt)" in query:
            inserted_edges.extend(p["edges"])
            return []
        return []

    rag.indexer.retry_query = fake_retry  # type: ignore[method-assign]
    await rag.indexer.build_all_hop_edges()

    rag.llm.get_embeddings.assert_not_awaited()
    assert seen_indexes == [rag.indexer.body_vector_index]
    assert inserted_edges == [{"src_id": "c1", "tgt_id": "c2", "score": 0.91}, {"src_id": "c1", "tgt_id": "c3", "score": 0.77}]


# 27. Traversal edge type toggles (USE_HOP_EDGES, USE_NEXT_EDGES, USE_WEIGHTED_HOP)
def test_traversal_cypher_edge_and_weight_toggles(monkeypatch):
    rag = GraphRAG(strategy="bihypo")

    monkeypatch.setattr(RAGConfig, "BIDIRECTIONAL_NEXT", True)
    monkeypatch.setattr(RAGConfig, "USE_HOP_EDGES", False)
    monkeypatch.setattr(RAGConfig, "USE_NEXT_EDGES", True)
    monkeypatch.setattr(RAGConfig, "USE_WEIGHTED_HOP", True)
    cypher_next = rag.retriever._build_traversal_cypher()  # noqa: SLF001
    assert "-[r:NEXT]-" in cypher_next
    assert "HOP" not in cypher_next
    assert "ORDER BY edge_score DESC" in cypher_next

    monkeypatch.setattr(RAGConfig, "USE_HOP_EDGES", True)
    monkeypatch.setattr(RAGConfig, "USE_NEXT_EDGES", False)
    monkeypatch.setattr(RAGConfig, "USE_WEIGHTED_HOP", False)
    cypher_hop_unweighted = rag.retriever._build_traversal_cypher()  # noqa: SLF001
    assert "-[r:HOP]->" in cypher_hop_unweighted
    assert "NEXT" not in cypher_hop_unweighted
    assert "1.0 AS edge_score" in cypher_hop_unweighted
    assert "ORDER BY edge_score DESC" not in cypher_hop_unweighted

    monkeypatch.setattr(RAGConfig, "USE_HOP_EDGES", False)
    monkeypatch.setattr(RAGConfig, "USE_NEXT_EDGES", False)
    assert rag.retriever._build_traversal_cypher() == ""  # noqa: SLF001


# 28. ABLATION_Q_MINUS=False + ABLATION_Q_PLUS=True keeps CHANNEL_BODY_WEIGHT for body channel
@pytest.mark.asyncio
async def test_retrieve_body_plus_qplus_channel_weights(monkeypatch):
    monkeypatch.setattr(RAGConfig, "ENABLE_QUERY_REWRITE", False)
    monkeypatch.setattr(RAGConfig, "HYPO_CHANNEL_VARIANT", "full")
    monkeypatch.setattr(RAGConfig, "ABLATION_Q_MINUS", False)
    monkeypatch.setattr(RAGConfig, "ABLATION_Q_PLUS", True)
    monkeypatch.setattr(RAGConfig, "CHANNEL_BODY_WEIGHT", 0.45)
    monkeypatch.setattr(RAGConfig, "CHANNEL_Q_PLUS_WEIGHT", 0.10)

    rag = GraphRAG(strategy="bihypo")
    rag.llm.get_embeddings = AsyncMock(return_value=[[1.0, 0.0]])

    called_channels: list[str] = []

    async def fake_hybrid(query: str, limit: int, channel: str = "body", query_embedding=None):
        _ = query, limit, query_embedding
        called_channels.append(channel)
        return [{"id": f"{channel}_1", "title": f"Doc_{channel}", "sent_id": 0, "text": channel, "vector_score": 0.8}]

    rag.retriever.hybrid_candidates = fake_hybrid  # type: ignore[method-assign]
    _, nodes = await rag.retrieve("test query", top_k=2)

    assert called_channels == ["body", "q_plus"]
    by_id = {n["id"]: n for n in nodes}
    assert by_id["body_1"]["rrf_score"] > by_id["q_plus_1"]["rrf_score"] * 4.0


# 29. HopRAG indexer preserves full prompt + passage past 3000 chars and strips JSON key whitespace
def test_hoprag_indexer_preserves_full_prompt_and_strips_json_keys(monkeypatch):
    import importlib.util
    from pathlib import Path
    from core.config import RAGConfig
    from models.hoprag.official_indexer import _install_openai_patches

    spec = importlib.util.spec_from_file_location(
        "hop_third_party_config",
        str(Path(__file__).resolve().parents[1] / "third_party" / "HopRAG" / "config.py"),
    )
    assert spec and spec.loader
    hop_cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hop_cfg)

    passage = "Christopher Nolan directed Inception in 2010. " * 30  # > 1,300 chars
    prompt_fixed = hop_cfg.extract_template_fixed_eng.format(sentences=[passage])
    prompt_pending = hop_cfg.extract_template_pending_eng.format(sentences=passage)
    assert len(prompt_fixed) > 4000
    assert len(prompt_pending) > 4000

    fake_tool = types.ModuleType("tool")
    seen_prompts: list[str] = []
    seen_max_tokens: list[int] = []

    def fake_orig(messages, return_json=True, model=None, max_tokens=4096, keys=None):
        _ = return_json, model, keys
        seen_prompts.append(messages[-1]["content"])
        seen_max_tokens.append(max_tokens)
        return (messages + [{"role": "assistant", "content": '{" Question List ": ["Who founded X?"]}'}],)

    fake_tool._get_chat_completion = fake_orig  # type: ignore[attr-defined]
    fake_tool.txt2obj = json.loads  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tool", fake_tool)

    _install_openai_patches()
    for prompt in (prompt_fixed, prompt_pending):
        qlist, _hist = fake_tool._get_chat_completion(
            [{"role": "user", "content": prompt}],
            keys=["Question List"],
            max_tokens=4096,
        )
        assert qlist == ["Who founded X?"]

    assert seen_prompts[0] == prompt_fixed
    assert seen_prompts[1] == prompt_pending
    assert "Christopher Nolan directed Inception in 2010." in seen_prompts[0]
    assert "Christopher Nolan directed Inception in 2010." in seen_prompts[1]
    assert seen_max_tokens == [RAGConfig.HOPRAG_MAX_OUTPUT_TOKENS, RAGConfig.HOPRAG_MAX_OUTPUT_TOKENS]


# 30. Small-scale HopRAG edge building (<=10 nodes) uses single chunked-topk path without KeyError
def test_hoprag_batched_create_edge_handles_small_node_counts(monkeypatch):
    import numpy as np
    from models.hoprag.official_indexer import _patch_create_edge_batched

    class _FakeBuilder:
        def __init__(self, driver):
            self.driver = driver
            self.edges = None
            self.abstract2chunk = None

        def create_edge(self, *_args, **_kwargs):
            raise AssertionError("Legacy upstream HopBuilder.create_edge should not be called")

    fake_hb = types.ModuleType("HopBuilder")
    fake_hb.QABuilder = _FakeBuilder  # type: ignore[attr-defined]
    fake_cfg = types.SimpleNamespace(edge_name="HO_small_p2a", neo4j_url="", neo4j_user="", neo4j_password="", neo4j_dbname="")
    monkeypatch.setitem(sys.modules, "HopBuilder", fake_hb)
    monkeypatch.setitem(sys.modules, "config", fake_cfg)

    recorded_runs: list[tuple[str, list[dict]]] = []

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def run(self, cypher, params):
            recorded_runs.append((cypher, params["rows"]))
            return iter([])

    class _FakeDriver:
        def session(self):
            return _FakeSession()

    _patch_create_edge_batched()
    builder = fake_hb.QABuilder(_FakeDriver())
    docid2nodes = {"d1.txt": [1, 2], "d2.txt": [3]}
    node2q = {
        (1, "d1.txt"): {
            "pending": [("Where is Y?", {"y"}, np.array([1.0, 0.0], dtype=np.float32))],
            "answerable": [("What is X?", {"x"}, np.array([0.0, 1.0], dtype=np.float32))],
        },
        (2, "d1.txt"): {
            "pending": [],
            "answerable": [("Detail inside d1?", {"z"}, np.array([0.2, 0.8], dtype=np.float32))],
        },
        (3, "d2.txt"): {
            "pending": [],
            "answerable": [("Where is Y?", {"y"}, np.array([1.0, 0.0], dtype=np.float32))],
        },
    }

    builder.create_edge(node2q, docid2nodes)
    assert len(builder.edges) == 1
    assert int(builder.edges.iloc[0]["node_id_x"]) == 1
    assert int(builder.edges.iloc[0]["node_id_y"]) == 3
    assert len(recorded_runs) >= 1








