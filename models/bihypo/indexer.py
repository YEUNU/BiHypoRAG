"""BiHypoRAG offline indexer: Neo4j schema, chunk/NEXT graph writes, and directional HOP edges."""
import asyncio
import hashlib
import logging
import random
import re
import time
from typing import Any, Optional

from neo4j.exceptions import ServiceUnavailable, SessionExpired, TransientError

from core.config import RAGConfig

from .chunker import extract_knowledge
from .text_utils import dedupe_preserve_order


logger = logging.getLogger(__name__)


def make_chunk_id(source: str, title: str, sent_id: int) -> str:
    return hashlib.md5(f"{source}-{title}-{sent_id}".encode()).hexdigest()


class BiHypoIndexer:
    def __init__(self, neo4j, llm, indexing_llm, strategy: str = "bihypo", corpus_tag: str = "default"):
        self.neo4j = neo4j
        self.llm = llm
        self.indexing_llm = indexing_llm
        self.strategy = strategy.lower()
        self.corpus_tag = corpus_tag or "default"

        safe_corpus = re.sub(r"[^A-Za-z0-9_]", "_", self.corpus_tag)
        prefix = self.strategy[:2].upper() + "_"
        self.chunk_label = f"{prefix}{safe_corpus}_Chunk"
        self.doc_label = f"{prefix}{safe_corpus}_Document"

        self.body_vector_index = f"{self.strategy}_{safe_corpus}_vector_idx"
        self.body_text_index = f"{self.strategy}_{safe_corpus}_text_idx"
        self.q_minus_vector_index = f"{self.strategy}_{safe_corpus}_qminus_vector_idx"
        self.q_plus_vector_index = f"{self.strategy}_{safe_corpus}_qplus_vector_idx"
        self.q_minus_text_index = f"{self.strategy}_{safe_corpus}_qminus_text_idx"
        self.q_plus_text_index = f"{self.strategy}_{safe_corpus}_qplus_text_idx"

        self.vector_dimensions = RAGConfig.EMBEDDING_DIMENSIONS
        self.max_retries = RAGConfig.RETRY_COUNT
        self._index_ready = False
        self._index_lock = asyncio.Lock()
        self._batch_lock = asyncio.Lock()
        self._pending_batch: list[dict[str, Any]] = []

    @staticmethod
    def _is_retryable(error: Exception) -> bool:
        if isinstance(error, (TransientError, ServiceUnavailable, SessionExpired)):
            return True
        text = str(error)
        return any(m in text for m in ("DeadlockDetected", "TransientError", "ServiceUnavailable"))

    async def retry_query(self, query: str, parameters: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        for attempt in range(self.max_retries):
            try:
                return await self.neo4j.execute_query(query, parameters)
            except Exception as exc:
                if not self._is_retryable(exc) or attempt == self.max_retries - 1:
                    raise
                delay = (RAGConfig.RETRY_DELAY * (2 ** attempt)) + random.uniform(0, RAGConfig.RETRY_DELAY)
                await asyncio.sleep(delay)
        return []

    async def setup_index(self) -> None:
        analyzer = re.sub(r"[^a-zA-Z0-9_\-]", "", RAGConfig.FULLTEXT_ANALYZER) or "english"
        vector_specs = [
            (self.body_vector_index, "body_embedding"),
            (self.q_minus_vector_index, "q_minus_embedding"),
            (self.q_plus_vector_index, "q_plus_embedding"),
        ]
        for index_name, prop_name in vector_specs:
            await self.neo4j.execute_query(
                f"""
                CREATE VECTOR INDEX {index_name} IF NOT EXISTS
                FOR (n:{self.chunk_label}) ON (n.{prop_name})
                OPTIONS {{indexConfig: {{`vector.dimensions`: $dimensions, `vector.similarity_function`: 'cosine'}}}}
                """,
                {"dimensions": self.vector_dimensions},
            )

        if RAGConfig.RECREATE_TEXT_INDEX:
            for index_name in (self.body_text_index, self.q_minus_text_index, self.q_plus_text_index):
                await self.neo4j.execute_query(f"DROP INDEX {index_name} IF EXISTS")

        await self.neo4j.execute_query(f"""
            CREATE FULLTEXT INDEX {self.body_text_index} IF NOT EXISTS
            FOR (n:{self.chunk_label}) ON EACH [n.text, n.chunk_summary]
            OPTIONS {{indexConfig: {{`fulltext.analyzer`: '{analyzer}'}}}}
        """)
        await self.neo4j.execute_query(f"""
            CREATE FULLTEXT INDEX {self.q_minus_text_index} IF NOT EXISTS
            FOR (n:{self.chunk_label}) ON EACH [n.q_minus_text]
            OPTIONS {{indexConfig: {{`fulltext.analyzer`: '{analyzer}'}}}}
        """)
        await self.neo4j.execute_query(f"""
            CREATE FULLTEXT INDEX {self.q_plus_text_index} IF NOT EXISTS
            FOR (n:{self.chunk_label}) ON EACH [n.q_plus_text]
            OPTIONS {{indexConfig: {{`fulltext.analyzer`: '{analyzer}'}}}}
        """)
        await self.neo4j.execute_query(f"CREATE INDEX {self.chunk_label}_id_idx IF NOT EXISTS FOR (n:{self.chunk_label}) ON (n.id)")
        await self.neo4j.execute_query(f"CREATE INDEX {self.doc_label}_fn_idx IF NOT EXISTS FOR (n:{self.doc_label}) ON (n.filename)")

    async def _ensure_index_ready(self) -> None:
        if self._index_ready:
            return
        async with self._index_lock:
            if not self._index_ready:
                await self.setup_index()
                self._index_ready = True

    async def _embed_sparse(self, texts: list[str]) -> list[list[float]]:
        positions = [i for i, t in enumerate(texts) if str(t or "").strip()]
        result: list[list[float]] = [[] for _ in texts]
        if not positions:
            return result
        payload = [str(texts[i]).strip() for i in positions]
        embeds = await self.llm.get_embeddings(payload, encoding_type="document")
        for out_i, src_i in enumerate(positions):
            if out_i < len(embeds):
                result[src_i] = embeds[out_i]
        return result

    async def create_document_node(self, filename: str, title: str) -> str:
        query = f"""
            MERGE (d:{self.doc_label} {{filename: $filename}})
            SET d.corpus = $corpus, d.title = $title, d.updated_at = timestamp()
            RETURN d.filename AS id
        """
        async with self._batch_lock:
            rows = await self.retry_query(query, {"filename": filename, "title": title, "corpus": self.corpus_tag})
        return rows[0]["id"] if rows else filename

    async def build_graph(self, knowledge: dict[str, Any], source: str, document_filename: str) -> None:
        await self._ensure_index_ready()
        chunks = knowledge.get("chunks", [])
        if not chunks:
            return

        body_texts = [str(c.get("text", "") or "") for c in chunks]
        q_minus_texts = [
            " ".join(dedupe_preserve_order([str(v or "") for v in c.get("q_minus", [])])).strip()
            for c in chunks
        ]

        q_plus_list: list[list[str]] = []
        q_plus_texts: list[str] = []
        for chunk in chunks:
            raw_qp = dedupe_preserve_order([str(v or "") for v in chunk.get("q_plus", [])])
            q_plus_list.append(raw_qp)
            q_plus_texts.append(" ".join(raw_qp).strip())

        empty_vecs = [[] for _ in body_texts]
        body_embeds, qm_embeds, qp_embeds = await asyncio.gather(
            self._embed_sparse(body_texts),
            self._embed_sparse(q_minus_texts) if RAGConfig.ABLATION_Q_MINUS else asyncio.sleep(0, result=empty_vecs),
            self._embed_sparse(q_plus_texts) if RAGConfig.ABLATION_Q_PLUS else asyncio.sleep(0, result=empty_vecs),
        )

        batch_data: list[dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            b_emb = body_embeds[idx] if idx < len(body_embeds) else []
            qm_emb = qm_embeds[idx] if RAGConfig.ABLATION_Q_MINUS and idx < len(qm_embeds) else []
            qp_emb = qp_embeds[idx] if RAGConfig.ABLATION_Q_PLUS and idx < len(qp_embeds) else []
            qp_items = q_plus_list[idx] if RAGConfig.ABLATION_Q_PLUS and idx < len(q_plus_list) else []
            if not b_emb:
                raise ValueError(f"Missing body embedding for chunk {chunk.get('sent_id')} in '{source}'.")

            stored_body = b_emb if RAGConfig.BODY_INDEX_SEPARATE else (qm_emb or b_emb)
            batch_data.append({
                "id": make_chunk_id(source, chunk["title"], chunk["sent_id"]),
                "text": chunk["text"],
                "source": source,
                "title": chunk["title"],
                "sent_id": chunk["sent_id"],
                "body_embedding": stored_body or None,
                "q_minus_embedding": qm_emb or None,
                "q_plus_embedding": qp_emb if (qp_emb and qp_items) else None,
                "q_minus_text": q_minus_texts[idx] if RAGConfig.ABLATION_Q_MINUS else "",
                "q_plus_text": q_plus_texts[idx] if RAGConfig.ABLATION_Q_PLUS else "",
                "q_plus": qp_items,
                "chunk_summary": chunk.get("summary", ""),
            })

        if not batch_data:
            return
        async with self._batch_lock:
            self._pending_batch.append({"data": batch_data, "doc_id": document_filename})
            if len(self._pending_batch) >= RAGConfig.NEO4J_BATCH_SIZE:
                await self._flush_unlocked()

    async def flush_graph_batch(self) -> None:
        async with self._batch_lock:
            await self._flush_unlocked()

    async def _flush_unlocked(self) -> None:
        if not self._pending_batch:
            return
        pending = self._pending_batch
        self._pending_batch = []

        chunk_rows: list[dict[str, Any]] = []
        next_pairs: list[dict[str, str]] = []
        for item in pending:
            doc_id = item["doc_id"]
            batch = item["data"]
            for idx, row in enumerate(batch):
                chunk_rows.append({**row, "doc_id": doc_id})
                if idx + 1 < len(batch):
                    next_pairs.append({"src_id": row["id"], "tgt_id": batch[idx + 1]["id"]})

        if chunk_rows:
            await self.retry_query(f"""
                UNWIND $chunks AS item
                MATCH (d:{self.doc_label} {{filename: item.doc_id}})
                MERGE (c:{self.chunk_label} {{id: item.id}})
                SET c.text = item.text, c.source = item.source, c.title = item.title,
                    c.sent_id = item.sent_id, c.corpus = $corpus,
                    c.body_embedding = item.body_embedding,
                    c.q_minus_embedding = item.q_minus_embedding,
                    c.q_plus_embedding = item.q_plus_embedding,
                    c.q_minus_text = item.q_minus_text,
                    c.q_plus_text = item.q_plus_text,
                    c.chunk_summary = item.chunk_summary
                MERGE (d)-[:CONTAINS]->(c)
            """, {"chunks": chunk_rows, "corpus": self.corpus_tag})

        if next_pairs:
            await self.retry_query(f"""
                UNWIND $pairs AS pair
                MATCH (c1:{self.chunk_label} {{id: pair.src_id}})
                MATCH (c2:{self.chunk_label} {{id: pair.tgt_id}})
                MERGE (c1)-[:NEXT]->(c2)
            """, {"pairs": next_pairs})

    async def index_document(self, filename: str, content: str) -> str:
        knowledge = await extract_knowledge(
            indexing_llm=self.indexing_llm,
            content=content,
            source=filename,
            corpus_tag=self.corpus_tag,
        )
        doc_id = await self.create_document_node(filename, knowledge.get("title", filename))
        await self.build_graph(knowledge, source=filename, document_filename=doc_id)
        return doc_id

    async def _find_hop_candidates(self, hop_src: dict[str, Any]) -> list[dict[str, Any]]:
        if RAGConfig.HOP_TARGET == "body":
            embed = hop_src.get("body_embed")
            if not embed:
                return []
            return await self.retry_query(
                """
                CALL db.index.vector.queryNodes($index, $k, $embed)
                YIELD node, score
                WHERE node.id <> $src_id AND node.source <> $src_source AND node.body_embedding IS NOT NULL
                RETURN node.id AS id, node.text AS text, score
                """,
                {"index": self.body_vector_index, "k": RAGConfig.HOP_CANDIDATE_K, "embed": embed, "src_id": hop_src["id"], "src_source": hop_src["source"]},
            )

        if RAGConfig.HOP_TARGET == "q_plus":
            embed = hop_src.get("q_plus_embed")
            if not embed:
                return []
            return await self.retry_query(
                """
                CALL db.index.vector.queryNodes($index, $k, $embed)
                YIELD node, score
                WHERE node.id <> $src_id AND node.source <> $src_source AND node.q_plus_embedding IS NOT NULL
                RETURN node.id AS id, node.text AS text, score
                """,
                {"index": self.q_plus_vector_index, "k": RAGConfig.HOP_CANDIDATE_K, "embed": embed, "src_id": hop_src["id"], "src_source": hop_src["source"]},
            )

        query_embed = hop_src.get("q_plus_query_embed")
        if not query_embed:
            raise ValueError(f"Missing query-mode Q+ embedding for chunk '{hop_src.get('id')}'.")

        async def _query_target(index_name: str, prop_name: str) -> list[dict[str, Any]]:
            return await self.retry_query(
                f"""
                CALL db.index.vector.queryNodes($index, $k, $embed)
                YIELD node, score
                WHERE node.id <> $src_id AND node.source <> $src_source AND node.{prop_name} IS NOT NULL
                RETURN node.id AS id, node.text AS text, score
                """,
                {"index": index_name, "k": RAGConfig.HOP_CANDIDATE_K, "embed": query_embed, "src_id": hop_src["id"], "src_source": hop_src["source"]},
            )

        tasks = [_query_target(self.body_vector_index, "body_embedding")]
        if RAGConfig.ABLATION_Q_MINUS:
            tasks.append(_query_target(self.q_minus_vector_index, "q_minus_embedding"))

        merged: dict[str, dict[str, Any]] = {}
        for rows in await asyncio.gather(*tasks):
            for row in rows:
                cid = str(row.get("id") or "")
                score = float(row.get("score") or 0.0)
                if cid and (cid not in merged or score > merged[cid]["score"]):
                    merged[cid] = {"id": cid, "text": row.get("text", ""), "score": score}
        return sorted(merged.values(), key=lambda x: x["score"], reverse=True)

    async def _process_hop_wave(self, wave: list[dict[str, Any]], sem: asyncio.Semaphore) -> list[dict[str, Any]]:
        if RAGConfig.HOP_TARGET not in ("q_plus", "body"):
            texts = [" ".join(src.get("q_plus", [])).strip() for src in wave]
            valid_idx = [i for i, t in enumerate(texts) if t]
            if valid_idx:
                q_embeds = await self.llm.get_embeddings([texts[i] for i in valid_idx], encoding_type="query")
                for out_i, src_i in enumerate(valid_idx):
                    if out_i < len(q_embeds) and q_embeds[out_i]:
                        wave[src_i]["q_plus_query_embed"] = q_embeds[out_i]

        async def _one(hop_src: dict[str, Any]) -> list[dict[str, Any]]:
            async with sem:
                candidates = await self._find_hop_candidates(hop_src)
                hop_src.pop("body_embed", None)
                hop_src.pop("q_plus_embed", None)
                hop_src.pop("q_plus_query_embed", None)
                if not candidates:
                    return []
                edges = [
                    {"src_id": hop_src["id"], "tgt_id": c["id"], "score": float(c.get("score", 0.0))}
                    for c in candidates
                ]
                edges.sort(key=lambda x: x["score"], reverse=True)
                return edges[: RAGConfig.HOP_LINK_LIMIT]

        groups = await asyncio.gather(*[_one(src) for src in wave])
        return [edge for group in groups for edge in group]

    async def list_indexed_filenames(self) -> set[str]:
        rows = await self.neo4j.execute_query(
            f"MATCH (d:{self.doc_label}) RETURN d.filename AS filename"
        )
        return {str(r["filename"]) for r in rows if r.get("filename")}

    async def wait_for_indexes_online(self, timeout_s: float = 120.0) -> None:
        required = {
            self.body_vector_index,
            self.q_minus_vector_index,
            self.q_plus_vector_index,
            self.body_text_index,
            self.q_minus_text_index,
            self.q_plus_text_index,
        }
        deadline = time.monotonic() + max(1.0, timeout_s)
        while True:
            rows = await self.neo4j.execute_query(
                "SHOW INDEXES YIELD name, state WHERE name IN $names RETURN name, state",
                {"names": sorted(required)},
            )
            states = {str(r["name"]): str(r["state"]) for r in rows}
            if required.issubset(states.keys()) and all(states[n] == "ONLINE" for n in required):
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Neo4j indexes not ONLINE within {timeout_s}s: {states}")
            await asyncio.sleep(0.5)

    async def build_all_hop_edges(self) -> None:
        is_body_knn = RAGConfig.HOP_TARGET == "body"
        if not is_body_knn and not RAGConfig.ABLATION_Q_PLUS:
            return
        await self.wait_for_indexes_online()
        sem = asyncio.Semaphore(max(1, RAGConfig.HOP_CONCURRENCY))
        page_size = max(100, RAGConfig.HOP_PAGE_SIZE)
        wave_size = max(1, RAGConfig.HOP_GATHER_WAVE)
        include_qp_vec = RAGConfig.HOP_TARGET == "q_plus"
        skip = 0
        while True:
            if is_body_knn:
                rows = await self.retry_query(
                    f"""
                    MATCH (c:{self.chunk_label})
                    WHERE c.body_embedding IS NOT NULL
                    RETURN c.id AS id, c.source AS source, c.body_embedding AS body_embed
                    ORDER BY c.id SKIP $skip LIMIT $limit
                    """,
                    {"skip": skip, "limit": page_size},
                )
            else:
                ret_embed = ", c.q_plus_embedding AS q_plus_embed" if include_qp_vec else ""
                rows = await self.retry_query(
                    f"""
                    MATCH (c:{self.chunk_label})
                    WHERE c.q_plus_embedding IS NOT NULL AND c.q_plus_text IS NOT NULL AND c.q_plus_text <> ''
                    RETURN c.id AS id, c.source AS source, c.q_plus_text AS q_plus_text{ret_embed}
                    ORDER BY c.id SKIP $skip LIMIT $limit
                    """,
                    {"skip": skip, "limit": page_size},
                )
            if not rows:
                break
            items = [
                {
                    "id": r["id"],
                    "source": r["source"],
                    "body_embed": r.get("body_embed"),
                    "q_plus_embed": r.get("q_plus_embed"),
                    "q_plus": [r["q_plus_text"]] if r.get("q_plus_text") else [],
                }
                for r in rows
            ]
            for start in range(0, len(items), wave_size):
                edges = await self._process_hop_wave(items[start : start + wave_size], sem)
                if edges:
                    await self.retry_query(f"""
                        UNWIND $edges AS edge
                        MATCH (src:{self.chunk_label} {{id: edge.src_id}})
                        MATCH (tgt:{self.chunk_label} {{id: edge.tgt_id}})
                        MERGE (src)-[r:HOP]->(tgt)
                        SET r.score = edge.score, r.type = 'pruned'
                    """, {"edges": edges})
            if len(items) < page_size:
                break
            skip += page_size
