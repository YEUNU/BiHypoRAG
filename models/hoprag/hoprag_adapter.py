"""HopRAG query runner wired to third_party/HopRAG/HopRetriever.py."""
import asyncio
import importlib
from pathlib import Path
import re
import sys
import threading
import types
from typing import Any, Optional

from core.config import RAGConfig
from core.neo4j_service import Neo4jService
from core.vllm_client import VLLMClient, get_llm_client
from utils.prompts import ANSWER_SYNTHESIS_TEMPLATE


def _format_context_from_nodes(nodes: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[[{n.get('title', 'Unknown')}, Chunk {n.get('sent_id', 0)}]]\n{n.get('text', '')}"
        for n in nodes
    )


def _run_coro_sync(coro, loop: Optional[asyncio.AbstractEventLoop] = None):
    base = RAGConfig.LLM_REQUEST_TIMEOUT or 300
    hard_timeout = base + 60

    if loop is not None and loop.is_running():
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop:
            fut = asyncio.run_coroutine_threadsafe(asyncio.wait_for(coro, timeout=hard_timeout), loop)
            return fut.result(timeout=hard_timeout + 5)

    async def _guarded():
        try:
            return await asyncio.wait_for(coro, timeout=hard_timeout)
        finally:
            await VLLMClient.global_close()

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_guarded())

    holder: dict[str, Any] = {}
    errors: dict[str, BaseException] = {}

    def _runner():
        try:
            holder["value"] = asyncio.run(_guarded())
        except BaseException as exc:
            errors["error"] = exc

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join()
    if "error" in errors:
        raise errors["error"]
    return holder.get("value")


def _install_missing_hoprag_stubs() -> None:
    """Install tiny import-time stubs for optional upstream dependencies."""
    if "torch" not in sys.modules:
        import contextlib
        torch_mod = types.ModuleType("torch")
        torch_mod.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
        torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)  # type: ignore[attr-defined]
        sys.modules["torch"] = torch_mod

    if "paddlenlp" not in sys.modules:
        paddlenlp = types.ModuleType("paddlenlp")
        paddlenlp.Taskflow = lambda *_a, **_kw: (lambda _text: [])  # type: ignore[attr-defined]
        sys.modules["paddlenlp"] = paddlenlp

    if "sentence_transformers" not in sys.modules:
        sentence_transformers = types.ModuleType("sentence_transformers")

        class _SentenceTransformer:
            def __init__(self, *_args, **_kwargs):
                pass

            def encode(self, documents, **_kwargs):
                dim = RAGConfig.EMBEDDING_DIMENSIONS
                return [0.0] * dim if isinstance(documents, str) else [[0.0] * dim for _ in documents]

        sentence_transformers.SentenceTransformer = _SentenceTransformer  # type: ignore[attr-defined]
        sys.modules["sentence_transformers"] = sentence_transformers

    if "modelscope" not in sys.modules:
        modelscope = types.ModuleType("modelscope")

        class _DummyModel:
            @classmethod
            def from_pretrained(cls, *_args, **_kwargs):
                return cls()

            def eval(self):
                return self

            def to(self, *_args, **_kwargs):
                return self

            @property
            def device(self):
                return "cpu"

            def __call__(self, *_args, **_kwargs):
                return types.SimpleNamespace(logits=[0.0])

        class _DummyTokenizer:
            @classmethod
            def from_pretrained(cls, *_args, **_kwargs):
                return cls()

            def __call__(self, *_args, **_kwargs):
                return {}

            def apply_chat_template(self, *_args, **_kwargs):
                return ""

            def batch_decode(self, *_args, **_kwargs):
                return [""]

        modelscope.AutoModelForCausalLM = _DummyModel  # type: ignore[attr-defined]
        modelscope.AutoTokenizer = _DummyTokenizer  # type: ignore[attr-defined]
        modelscope.AutoModelForSequenceClassification = _DummyModel  # type: ignore[attr-defined]
        sys.modules["modelscope"] = modelscope


class HopRAGAdapter:
    """HopRAG benchmark runner executing official HopRetriever graph traversal."""

    def __init__(
        self,
        model_id: str = "local",
        max_hop: int = 4,
        top_k: int = 10,
        corpus_tag: str = "default",
    ):
        self.model_id = model_id
        self.max_hop = max_hop
        self.top_k = top_k
        self.corpus_tag = corpus_tag
        self._active_loop: Optional[asyncio.AbstractEventLoop] = None

        self.llm = get_llm_client(model_id)
        self.vllm = get_llm_client(model_id)
        self.neo4j = Neo4jService()

        safe_corpus = re.sub(r"[^A-Za-z0-9_]", "_", self.corpus_tag)
        self.prefix = "HO_"
        self.chunk_label = f"{self.prefix}{safe_corpus}"
        self.edge_type = f"{self.prefix}{safe_corpus}_p2a"
        self.vector_index = f"{self.prefix}{safe_corpus}_node_dense_idx"

        self._hop_module = self._load_official_hop_module()
        self._configure_official_hop_runtime()
        self._retriever = self._build_official_retriever()

    def _load_official_hop_module(self):
        _install_missing_hoprag_stubs()
        hop_root = Path(__file__).resolve().parents[2] / "third_party" / "HopRAG"
        if not hop_root.exists():
            raise RuntimeError(f"Official HopRAG not found: {hop_root}")
        root_text = str(hop_root)
        if root_text not in sys.path:
            sys.path.insert(0, root_text)
        return importlib.import_module("HopRetriever")

    def _configure_official_hop_runtime(self) -> None:
        hop_module = self._hop_module
        tool_module = importlib.import_module("tool")

        expand_logic_query = (
            "MATCH (dense_node:" + self.chunk_label
            + ")-[r:" + self.edge_type
            + "]-(logic_node:" + self.chunk_label + ") "
            "WHERE dense_node.text=$text "
            "RETURN logic_node"
        )
        expand_node_edge_query = (
            "MATCH (dense_node:" + self.chunk_label
            + ")-[out_edge:" + self.edge_type
            + "]-(out_node:" + self.chunk_label + ") "
            "WHERE dense_node.text=$text "
            "RETURN out_node, out_edge"
        )
        get_out_edge_query = (
            "MATCH (n:" + self.chunk_label
            + ")-[r:" + self.edge_type
            + "]->(m:" + self.chunk_label + ") "
            "WHERE n.embed=$embed AND n.text=$text "
            "RETURN r as out_edge, m as out_node"
        )

        def _load_embed_model(_name):
            return object()

        def _get_doc_embeds(documents, _model):
            if isinstance(documents, str):
                return _run_coro_sync(self.vllm.get_embedding(documents), loop=self._active_loop)
            docs = [str(d) for d in documents]
            return _run_coro_sync(self.vllm.get_embeddings(docs), loop=self._active_loop)

        def _load_language_model(model_name):
            return model_name

        def _get_chat_completion(chat, return_json=True, model=None, max_tokens=4096, keys=None):
            messages = chat if isinstance(chat, list) else [{"role": "user", "content": str(chat)}]
            _ = model, max_tokens
            if not return_json:
                response = _run_coro_sync(self.llm.generate_response(messages, temperature=0.0), loop=self._active_loop)
                return response, messages
            generated = _run_coro_sync(self.llm.generate_json(messages, temperature=0.0), loop=self._active_loop)
            norm_map = {str(k).strip().lower(): v for k, v in generated.items()}
            values = [norm_map.get(str(k).strip().lower(), "") for k in (keys or [])]
            return (*values, messages)

        sparse_node_index = self.vector_index.replace("_node_dense_idx", "_node_sparse_idx")
        sparse_edge_index = self.vector_index.replace("_node_dense_idx", "_edge_sparse_idx")
        dense_edge_index = self.vector_index.replace("_node_dense_idx", "_edge_dense_idx")

        for target in (hop_module, tool_module):
            target.neo4j_url = RAGConfig.NEO4J_URI
            target.neo4j_user = RAGConfig.NEO4J_USER
            target.neo4j_password = RAGConfig.NEO4J_PASSWORD
            target.neo4j_dbname = RAGConfig.NEO4J_DATABASE
            target.node_dense_index_name = self.vector_index
            target.node_sparse_index_name = sparse_node_index
            target.edge_sparse_index_name = sparse_edge_index
            target.edge_dense_index_name = dense_edge_index
            target.expand_logic_query = expand_logic_query
            target.expand_node_edge_query = expand_node_edge_query
            target.get_out_edge_query = get_out_edge_query
            target.load_embed_model = _load_embed_model
            target.get_doc_embeds = _get_doc_embeds
            target.load_language_model = _load_language_model
            target.get_chat_completion = _get_chat_completion

    def _build_official_retriever(self):
        hop_cls = getattr(self._hop_module, "HopRetriever")
        retriever = hop_cls(
            llm=self.model_id,
            max_hop=self.max_hop,
            entry_type="node",
            if_hybrid=False,
            if_trim=False,
            tol=2,
            topk=max(self.top_k * 2, self.top_k),
            traversal="bfs_node",
            mock_dense=False,
            mock_sparse=False,
            reranker=None,
        )
        hop_module = self._hop_module

        def _parameterized_dense_retrieve_node(_self, embedding, context):
            emb = embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)
            cypher = (
                "CALL db.index.vector.queryNodes($index, 40, $embedding) "
                "YIELD node AS dense_node, score AS dense_score "
                "RETURN dense_node, dense_score ORDER BY dense_score DESC"
            )
            start_dense = []
            with _self.driver.session() as session:
                result = session.run(cypher, {"index": hop_module.node_dense_index_name, "embedding": emb})
                if result is None:
                    return None
                for record in result:
                    start_dense.append((record["dense_node"], record["dense_score"]))
            start_dense = sorted(start_dense, key=lambda x: x[1], reverse=True)
            start_dense = [(node, score) for node, score in start_dense if node["text"] not in context]
            return start_dense or None

        def _parameterized_dense_retrieve_edge(_self, embedding, context):
            emb = embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)
            cypher = (
                "CALL db.index.vector.queryRelationships($index, 40, $embedding) "
                "YIELD relationship AS dense_edge, score AS dense_score "
                "WITH dense_edge, dense_score "
                "MATCH (startNode)-[dense_edge]->(endNode) "
                "RETURN endNode, dense_edge, dense_score"
            )
            start_dense = []
            with _self.driver.session() as session:
                result = session.run(cypher, {"index": hop_module.edge_dense_index_name, "embedding": emb})
                if result is None:
                    return None
                for record in result:
                    start_dense.append((record["endNode"], record["dense_edge"], record["dense_score"]))
            return [(node, score) for node, _edge, score in start_dense if node["text"] not in context]

        retriever.dense_retrieve_node = types.MethodType(_parameterized_dense_retrieve_node, retriever)
        retriever.dense_retrieve_edge = types.MethodType(_parameterized_dense_retrieve_edge, retriever)
        return retriever

    async def _run_official_retrieval(self, query: str) -> list[str]:
        self._active_loop = asyncio.get_running_loop()
        context_texts, _ = await asyncio.to_thread(self._retriever.search_docs, query)
        if not isinstance(context_texts, list):
            return []
        return [str(t) for t in context_texts if isinstance(t, str) and t.strip()]

    async def _lookup_nodes_by_text(self, texts: list[str]) -> list[dict[str, Any]]:
        if not texts:
            return []
        query = f"""
            UNWIND range(0, size($texts) - 1) AS idx
            WITH idx, $texts[idx] AS target_text
            MATCH (n:{self.chunk_label})
            WHERE n.text = target_text
            RETURN idx, id(n) AS id, coalesce(n.source, '') AS title,
                   0 AS sent_id, n.text AS text, n.embed AS embedding,
                   coalesce(n.source, '') AS source
            ORDER BY idx ASC
        """
        async with self.neo4j.driver.session() as session:
            result = await session.run(query, {"texts": texts})  # type: ignore
            rows = [dict(r) async for r in result]

        by_idx: dict[int, dict[str, Any]] = {}
        for row in rows:
            idx = int(row.get("idx", -1))
            if idx < 0 or idx in by_idx:
                continue
            by_idx[idx] = row

        ordered: list[dict[str, Any]] = []
        for idx in range(len(texts)):
            if idx in by_idx:
                node = by_idx[idx]
                node.pop("idx", None)
                ordered.append(node)
        return ordered

    async def retrieve(self, query: str, top_k: int = 5) -> tuple[str, list[dict[str, Any]]]:
        context_texts = await self._run_official_retrieval(query)
        candidates = await self._lookup_nodes_by_text(context_texts)
        if not candidates:
            return "", []
        nodes = candidates[:top_k]
        return _format_context_from_nodes(nodes), nodes

    async def run_workflow(self, query: str, history: Optional[list[dict[str, Any]]] = None) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        _ = history
        context, nodes = await self.retrieve(query, top_k=self.top_k)
        if not context:
            return "Insufficient evidence.", [], []

        prompt = ANSWER_SYNTHESIS_TEMPLATE.format(context=context, query=query)
        messages = [{"role": "user", "content": prompt}]
        answer = await self.llm.generate_response(messages)
        trace = [{"step": "hoprag_official_hopretriever_qa", "input": messages, "output": answer}]
        sources = [
            {
                "doc": n.get("source") or n.get("title", ""),
                "text": n.get("text", ""),
                "sent_id": n.get("sent_id", 0),
            }
            for n in nodes
        ]
        return answer, sources, trace
