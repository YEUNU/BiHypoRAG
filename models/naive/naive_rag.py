"""Baseline Naive RAG using identical sentence chunking and dense vector retrieval."""
import asyncio
import hashlib
import logging
import re
from typing import Optional

from core.config import RAGConfig
from core.neo4j_service import Neo4jService
from core.vllm_client import VLLMClient
from models.bihypo.chunker import parse_document_text
from utils.prompts import ANSWER_SYNTHESIS_TEMPLATE


class NaiveRAG:
    def __init__(self, strategy: str = "naive", corpus_tag: Optional[str] = "default"):
        self.logger = logging.getLogger(__name__)
        self.strategy = strategy.lower()
        self.prefix = self.strategy[:2].upper() + "_"
        self.corpus_tag = corpus_tag or "default"
        safe_token = self._safe_token(self.corpus_tag)
        self.chunk_label = f"{self.prefix}{safe_token}_Chunk"
        self.vector_index = f"{self.strategy}_{safe_token}_vector_idx"

        self.neo4j = Neo4jService()
        self.vllm = VLLMClient()
        self._index_ready = False
        self._lock = asyncio.Lock()

    @staticmethod
    def _safe_token(value: str) -> str:
        token = re.sub(r"[^A-Za-z0-9_]", "_", str(value))
        token = re.sub(r"_+", "_", token).strip("_")
        return token or "default"

    async def setup_index(self) -> None:
        try:
            await self.neo4j.execute_query(
                f"""
                CREATE VECTOR INDEX {self.vector_index} IF NOT EXISTS
                FOR (n:{self.chunk_label}) ON (n.embedding)
                OPTIONS {{indexConfig: {{
                    `vector.dimensions`: $dimensions,
                    `vector.similarity_function`: 'cosine'
                }}}}
                """,
                {"dimensions": RAGConfig.EMBEDDING_DIMENSIONS},
            )
            await self.neo4j.execute_query(
                f"CREATE INDEX {self.chunk_label}_id_idx IF NOT EXISTS FOR (n:{self.chunk_label}) ON (n.id)"
            )
        except Exception as exc:
            if "EquivalentSchemaRuleAlreadyExists" in str(exc) or "equivalent index already exists" in str(exc).lower():
                self.logger.debug("Index already exists (concurrent creation): %s", self.vector_index)
            else:
                raise

    async def list_indexed_filenames(self) -> set[str]:
        rows = await self.neo4j.execute_query(
            f"MATCH (c:{self.chunk_label}) RETURN DISTINCT c.source AS source"
        )
        return {str(r["source"]) for r in rows if r.get("source")}

    async def index_document(self, filename: str, content: str) -> Optional[str]:
        if not self._index_ready:
            await self.setup_index()
            self._index_ready = True

        title, sentences = parse_document_text(filename, content)
        if not sentences:
            return None

        max_sents = max(1, RAGConfig.MAX_CHUNK_SENTENCES)
        chunks = [" ".join(sentences[i : i + max_sents]) for i in range(0, len(sentences), max_sents)]

        embeddings = await self.vllm.get_embeddings(chunks)
        if len(embeddings) != len(chunks):
            raise ValueError(f"NaiveRAG embedding count mismatch for {filename}")

        batch_data = []
        for i, (chk, emb) in enumerate(zip(chunks, embeddings, strict=True)):
            if not emb:
                raise ValueError(f"Empty embedding at chunk {i} for {filename}")
            chunk_id = hashlib.md5(f"naive|{self.corpus_tag}|{filename}|{title}|{i}".encode()).hexdigest()
            batch_data.append({
                "id": chunk_id,
                "text": chk,
                "source": filename,
                "title": title,
                "sent_id": i,
                "embedding": emb,
                "corpus": self.corpus_tag,
            })

        async with self._lock:
            async with self.neo4j.driver.session() as session:
                query = f"""
                    UNWIND $batch AS item
                    MERGE (c:{self.chunk_label} {{id: item.id, corpus: item.corpus}})
                    SET c.text = item.text,
                        c.source = item.source,
                        c.title = item.title,
                        c.sent_id = item.sent_id,
                        c.corpus = item.corpus,
                        c.embedding = item.embedding
                """
                await session.run(query, batch=batch_data)  # type: ignore

        self.logger.info("NaiveRAG: Indexed %d chunks for %s", len(batch_data), title)
        return filename

    async def retrieve(self, query: str, top_k: int = 5) -> tuple[str, list[dict]]:
        query_embedding = await self.vllm.get_embedding(query)

        async with self.neo4j.driver.session() as session:
            cypher_query = f"""
                CALL db.index.vector.queryNodes('{self.vector_index}', $k, $embedding)
                YIELD node, score
                RETURN node.text AS text, node.title AS title, node.sent_id AS sent_id, score
            """
            result = await session.run(cypher_query, {"k": top_k, "embedding": query_embedding})  # type: ignore
            nodes = [dict(rec) async for rec in result]

        context_parts = [f"[[{n['title']}, {n['sent_id']}]]\n{n['text']}" for n in nodes]
        return "\n\n---\n\n".join(context_parts), nodes

    async def run_workflow(self, query: str, history: Optional[list[dict]] = None) -> tuple[str, list[dict], list[dict]]:
        _ = history
        context, nodes = await self.retrieve(query, top_k=RAGConfig.DEFAULT_TOP_K)

        prompt = ANSWER_SYNTHESIS_TEMPLATE.format(context=context, query=query)
        messages = [{"role": "user", "content": prompt}]

        answer = await self.vllm.generate_response(messages)
        trace = [{"step": "naive_qa", "input": messages, "output": answer}]
        sources = [{"doc": n["title"], "text": n["text"], "sent_id": n["sent_id"]} for n in nodes]
        return answer, sources, trace
