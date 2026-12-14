"""BiHypoRAG main entry class combining indexing and retrieval modules directly."""
from typing import Any, Optional

from core.config import RAGConfig
from core.neo4j_service import Neo4jService
from core.vllm_client import VLLMClient, get_llm_client
from utils.prompts import ANSWER_SYNTHESIS_TEMPLATE

from .indexer import BiHypoIndexer
from .retriever import BiHypoRetriever


class GraphRAG:
    def __init__(
        self,
        strategy: str = "bihypo",
        indexing_model_id: Optional[str] = None,
        corpus_tag: Optional[str] = None,
    ):
        self.strategy = strategy.lower()
        self.corpus_tag = corpus_tag or "default"
        self.neo4j = Neo4jService()
        self.llm = VLLMClient()
        self.indexing_llm = get_llm_client(indexing_model_id or RAGConfig.DEFAULT_MODEL)

        self.indexer = BiHypoIndexer(
            neo4j=self.neo4j,
            llm=self.llm,
            indexing_llm=self.indexing_llm,
            strategy=self.strategy,
            corpus_tag=self.corpus_tag,
        )
        self.retriever = BiHypoRetriever(
            neo4j=self.neo4j,
            llm=self.llm,
            indexer=self.indexer,
        )

    @staticmethod
    def _build_unique_sources(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        unique: list[dict[str, Any]] = []
        seen: set[tuple[Any, Any]] = set()
        for row in rows:
            doc = row.get("title") or row.get("doc") or "Unknown"
            sent_id = row.get("sent_id", 0)
            key = (doc, sent_id)
            if key in seen:
                continue
            seen.add(key)
            unique.append({"doc": doc, "text": row.get("text", ""), "sent_id": sent_id})
        return unique

    # Indexing delegation
    async def setup_index(self) -> None:
        await self.indexer.setup_index()

    async def list_indexed_filenames(self) -> set[str]:
        return await self.indexer.list_indexed_filenames()

    async def index_document(self, filename: str, content: str) -> str:
        return await self.indexer.index_document(filename, content)

    async def flush_graph_batch(self) -> None:
        await self.indexer.flush_graph_batch()

    async def build_all_hop_edges(self) -> None:
        await self.indexer.build_all_hop_edges()

    # Retrieval delegation
    async def retrieve(self, query: str, top_k: int = 10) -> tuple[str, list[dict[str, Any]]]:
        return await self.retriever.retrieve(query, top_k=top_k)

    async def graph_search(self, query: str, depth: int = 1, top_k: int = 10) -> tuple[str, list[dict[str, Any]]]:
        if RAGConfig.ENABLE_BRIDGE_EXPANSION:
            return await self.retriever.bridge_graph_search(query, depth=depth, top_k=top_k)
        return await self.retriever.graph_search(query, depth=depth, top_k=top_k)

    async def run_workflow(
        self,
        user_query: str,
        history: Optional[list[dict[str, Any]]] = None,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        _ = history
        depth = RAGConfig.GRAPH_HOP_DEPTH
        top_k = RAGConfig.DEFAULT_TOP_K

        if depth > 0 or RAGConfig.ENABLE_BRIDGE_EXPANSION:
            context, nodes = await self.graph_search(user_query, depth=depth, top_k=top_k)
        else:
            context, nodes = await self.retrieve(user_query, top_k=top_k)

        retrieved_nodes = nodes if isinstance(nodes, list) else []
        sources = self._build_unique_sources(retrieved_nodes)
        top_score = max(
            (
                float(
                    n.get("combined_score")
                    if n.get("combined_score") is not None
                    else n.get("final_score", n.get("score", 0.0))
                )
                for n in retrieved_nodes
            ),
            default=0.0,
        )

        trace: list[dict[str, Any]] = [{
            "step": "retrieve",
            "input": {"query": user_query, "top_k": top_k, "graph_depth": depth},
            "output": {"retrieved_sources": len(sources), "top_retrieval_score": top_score},
        }]

        if not context:
            answer = "Insufficient evidence."
            trace.append({"step": "synthesis", "output": {"answer": answer, "reason": "empty_context"}})
            return answer, sources, trace

        prompt = ANSWER_SYNTHESIS_TEMPLATE.format(context=context, query=user_query)
        answer = await self.llm.generate_response([{"role": "user", "content": prompt}])
        trace.append({"step": "synthesis", "output": {"answer": answer}})
        return answer, sources, trace
