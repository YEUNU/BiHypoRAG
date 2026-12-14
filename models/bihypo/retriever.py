"""BiHypoRAG query-time retrieval, embedding+RRF scoring, and weighted offline HOP/NEXT traversal."""
import asyncio
import re
from typing import Any, Optional

from core.config import RAGConfig
from utils.prompts import (
    BRIDGE_EXPANSION_FORMAT,
    BRIDGE_EXPANSION_PROMPT,
    QUERY_REWRITE_FORMAT,
    QUERY_REWRITE_PROMPT,
)

from .indexer import BiHypoIndexer
from .text_utils import (
    build_context_from_nodes,
    cosine_similarity,
    node_identity,
    normalize_term,
    sanitize_fulltext_query,
)


class BiHypoRetriever:
    def __init__(self, neo4j, llm, indexer: BiHypoIndexer):
        self.neo4j = neo4j
        self.llm = llm
        self.indexer = indexer

    def _channel_indices(self, channel: str) -> tuple[str, str, str, str]:
        if channel == "q_minus":
            return (
                self.indexer.q_minus_vector_index,
                self.indexer.q_minus_text_index,
                "node.q_minus_embedding IS NOT NULL",
                "node.q_minus_text IS NOT NULL",
            )
        if channel == "q_plus":
            return (
                self.indexer.q_plus_vector_index,
                self.indexer.q_plus_text_index,
                "node.q_plus_embedding IS NOT NULL",
                "node.q_plus_text IS NOT NULL",
            )
        return (
            self.indexer.body_vector_index,
            self.indexer.body_text_index,
            "node.body_embedding IS NOT NULL",
            "",
        )

    async def rewrite_query(self, query: str) -> list[str]:
        if not query or not RAGConfig.ENABLE_QUERY_REWRITE:
            return []
        messages = [
            {"role": "user", "content": QUERY_REWRITE_PROMPT.format(query=query)},
            {"role": "user", "content": QUERY_REWRITE_FORMAT},
        ]
        data = await self.llm.generate_json(messages, apply_default_sampling=False)
        rewrites = data.get("positive_queries", [])
        if not isinstance(rewrites, list):
            raise ValueError(f"Expected list for 'positive_queries', got {type(rewrites).__name__}")
        unique: list[str] = []
        seen = {normalize_term(query)}
        for item in rewrites:
            if not isinstance(item, str):
                continue
            norm = normalize_term(item)
            if norm and norm not in seen:
                seen.add(norm)
                unique.append(item.strip())
        return unique[: max(0, RAGConfig.QUERY_REWRITE_COUNT)]

    async def hybrid_candidates(
        self,
        query: str,
        limit: int,
        channel: str = "body",
        query_embedding: Optional[list[float]] = None,
    ) -> list[dict[str, Any]]:
        embed = query_embedding if query_embedding else await self.llm.get_embedding(query)
        if not embed:
            return []

        vec_idx, txt_idx, vec_filter, txt_filter = self._channel_indices(channel)
        ft_query = sanitize_fulltext_query(query) or normalize_term(query) or str(query or "")

        vec_cypher = f"""
            CALL db.index.vector.queryNodes('{vec_idx}', $limit, $embedding)
            YIELD node, score
            {('WHERE ' + vec_filter) if vec_filter else ''}
            RETURN node.id AS id, node.title AS title, node.sent_id AS sent_id,
                   node.text AS text, node.source AS source, score, $channel AS channel
        """
        ft_cypher = f"""
            CALL db.index.fulltext.queryNodes('{txt_idx}', $query, {{limit: $limit}})
            YIELD node, score
            {('WHERE ' + txt_filter) if txt_filter else ''}
            RETURN node.id AS id, node.title AS title, node.sent_id AS sent_id,
                   node.text AS text, node.source AS source, score, $channel AS channel
        """

        async def _run_vec():
            async with self.neo4j.driver.session() as session:
                res = await session.run(vec_cypher, {"limit": RAGConfig.VECTOR_SEARCH_LIMIT, "embedding": embed, "channel": channel})  # type: ignore
                return [dict(r) async for r in res]

        async def _run_ft():
            async with self.neo4j.driver.session() as session:
                res = await session.run(ft_cypher, {"query": ft_query, "limit": RAGConfig.TEXT_SEARCH_LIMIT, "channel": channel})  # type: ignore
                return [dict(r) async for r in res]

        vec_nodes, ft_nodes = await asyncio.gather(_run_vec(), _run_ft())

        merged: dict[str, dict[str, Any]] = {}
        for weight, is_vec, nodes in (
            (RAGConfig.RRF_VECTOR_WEIGHT, True, vec_nodes),
            (RAGConfig.RRF_TEXT_WEIGHT, False, ft_nodes),
        ):
            for rank, node in enumerate(nodes):
                nid = node_identity(node)
                if nid not in merged:
                    item = dict(node)
                    item["rrf_score"] = 0.0
                    item["vector_score"] = 0.0
                    merged[nid] = item
                merged[nid]["rrf_score"] += weight * (1.0 / (RAGConfig.RRF_K_CONSTANT + rank))
                if is_vec:
                    merged[nid]["vector_score"] = max(merged[nid]["vector_score"], float(node.get("score") or 0.0))

        return sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)[:limit]

    async def score_candidates(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int,
        query_embedding: Optional[list[float]] = None,
        score_decay: float = 1.0,
        hop_depth: int = 0,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        raw_rrfs = [max(0.0, float(c.get("rrf_score", 0.0) or 0.0)) for c in candidates]
        max_rrf = max(raw_rrfs) if raw_rrfs else 0.0

        cos_scores: list[Optional[float]] = []
        local_idx: list[int] = []
        embed_idx: list[int] = []
        for idx, node in enumerate(candidates):
            vs = node.get("vector_score")
            if vs is not None and float(vs) > 0.0:
                cos_scores.append(max(0.0, min(1.0, float(vs))))
            elif node.get("body_embedding"):
                cos_scores.append(None)
                local_idx.append(idx)
            else:
                cos_scores.append(None)
                embed_idx.append(idx)

        if local_idx or embed_idx:
            q_emb = query_embedding if query_embedding else await self.llm.get_embedding(query)
            if q_emb:
                for idx in local_idx:
                    raw_cos = cosine_similarity(q_emb, candidates[idx]["body_embedding"])
                    cos_scores[idx] = max(0.0, min(1.0, (1.0 + raw_cos) / 2.0))
                if embed_idx:
                    doc_embs = await self.llm.get_embeddings(
                        [str(candidates[i].get("text", "") or "") for i in embed_idx],
                        encoding_type="document",
                    )
                    for out_i, cand_i in enumerate(embed_idx):
                        emb = doc_embs[out_i] if out_i < len(doc_embs) else []
                        raw_cos = cosine_similarity(q_emb, emb)
                        cos_scores[cand_i] = max(0.0, min(1.0, (1.0 + raw_cos) / 2.0))

        alpha = max(0.0, min(1.0, RAGConfig.RERANK_FREE_ALPHA))
        for idx, node in enumerate(candidates):
            cos = cos_scores[idx] if cos_scores[idx] is not None else 0.0
            if hop_depth > 0:
                structural_score = max(0.0, min(1.0, float(node.get("edge_score", 0.0) or 0.0)))
            else:
                structural_score = (raw_rrfs[idx] / max_rrf) if max_rrf > 0.0 else 0.0
            score = ((1.0 - alpha) * cos) + (alpha * structural_score)
            node["cos_score"] = cos
            node["norm_rrf_score"] = structural_score
            node["combined_score"] = score
            node["hop_depth"] = hop_depth
            node["final_score"] = score * score_decay

        ranked = sorted(candidates, key=lambda x: x.get("final_score", 0.0), reverse=True)
        return ranked[:top_k]

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        query_embedding: Optional[list[float]] = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        rewrites = await self.rewrite_query(query)
        variants = [query] + rewrites

        if query_embedding is not None:
            rewrite_embeds = await self.llm.get_embeddings(rewrites, encoding_type="query") if rewrites else []
            if len(rewrite_embeds) != len(rewrites):
                raise ValueError(f"Rewrite embedding count mismatch: expected {len(rewrites)}, got {len(rewrite_embeds)}")
            variant_embeds: list[list[float]] = [query_embedding] + rewrite_embeds
        else:
            batch = await self.llm.get_embeddings(variants, encoding_type="query")
            if len(batch) != len(variants):
                raise ValueError(f"Query variant embedding count mismatch: expected {len(variants)}, got {len(batch)}")
            variant_embeds = batch

        pool: dict[str, dict[str, Any]] = {}
        limit_full = max(20, top_k * 8)
        limit_body = max(10, top_k * 4)
        variant = RAGConfig.HYPO_CHANNEL_VARIANT

        specs: list[tuple[int, str, int, float]] = []
        for idx in range(len(variants)):
            qw = 1.0 if idx == 0 else RAGConfig.QUERY_REWRITE_WEIGHT
            if variant == "qminus_only":
                specs.append((idx, "q_minus", limit_full, qw))
            elif variant == "qplus_only":
                specs.append((idx, "q_plus", limit_full, qw))
            elif variant == "single_combined":
                specs.append((idx, "q_minus", limit_full, qw * 0.5))
                specs.append((idx, "q_plus", limit_full, qw * 0.5))
            else:
                if RAGConfig.ABLATION_Q_MINUS:
                    specs.append((idx, "q_minus", limit_full, qw * RAGConfig.CHANNEL_Q_MINUS_WEIGHT))
                    specs.append((idx, "body", limit_body, qw * RAGConfig.CHANNEL_BODY_WEIGHT))
                else:
                    body_w = RAGConfig.CHANNEL_BODY_WEIGHT if RAGConfig.ABLATION_Q_PLUS else 1.0
                    specs.append((idx, "body", limit_full, qw * body_w))
                if RAGConfig.ABLATION_Q_PLUS:
                    specs.append((idx, "q_plus", limit_body, qw * RAGConfig.CHANNEL_Q_PLUS_WEIGHT))

        batches = await asyncio.gather(
            *[self.hybrid_candidates(variants[i], limit=lim, channel=ch, query_embedding=variant_embeds[i]) for i, ch, lim, _w in specs]
        )
        for (_i, _ch, _lim, weight), nodes in zip(specs, batches, strict=False):
            for rank, node in enumerate(nodes):
                nid = node_identity(node)
                if nid not in pool:
                    item = dict(node)
                    item["rrf_score"] = 0.0
                    item.setdefault("vector_score", 0.0)
                    pool[nid] = item
                pool[nid]["rrf_score"] += weight * (1.0 / (RAGConfig.RRF_K_CONSTANT + rank))
                pool[nid]["vector_score"] = max(pool[nid]["vector_score"], float(node.get("vector_score") or 0.0))

        if not pool:
            return "", []

        cands = sorted(pool.values(), key=lambda x: x["rrf_score"], reverse=True)[: max(24, top_k * 8)]
        final_nodes = await self.score_candidates(query, cands, top_k=top_k, query_embedding=variant_embeds[0])
        if not final_nodes:
            return "", []
        return build_context_from_nodes(final_nodes), final_nodes

    def _build_traversal_cypher(self) -> str:
        edge_types: list[str] = []
        if RAGConfig.USE_NEXT_EDGES:
            edge_types.append("NEXT")
        if RAGConfig.USE_HOP_EDGES:
            edge_types.append("HOP")
        if not edge_types:
            return ""

        chunk_label = self.indexer.chunk_label
        has_next = "NEXT" in edge_types
        has_hop = "HOP" in edge_types
        rel_types = "|".join(edge_types)
        if has_next and RAGConfig.BIDIRECTIONAL_NEXT:
            rel = f"-[r:{rel_types}]-"
            dir_filter = "\n              AND (type(r) = 'NEXT' OR startNode(r) = src)" if has_hop else ""
        else:
            rel = f"-[r:{rel_types}]->"
            dir_filter = ""

        if RAGConfig.USE_WEIGHTED_HOP:
            score_expr = "max(coalesce(r.score, $next_edge_score)) AS edge_score"
            order_clause = "\n            ORDER BY edge_score DESC"
        else:
            score_expr = "1.0 AS edge_score"
            order_clause = ""

        return f"""
            UNWIND $frontier_ids AS src_id
            MATCH (src:{chunk_label} {{id: src_id}}){rel}(related:{chunk_label})
            WHERE NOT related.id IN $visited_ids{dir_filter}
            WITH related, src_id, {score_expr}, collect(DISTINCT type(r))[0] AS edge_type{order_clause}
            LIMIT $limit
            RETURN related.id AS id, related.title AS title, related.sent_id AS sent_id,
                   related.text AS text, related.source AS source,
                   related.body_embedding AS body_embedding, src_id, edge_score, edge_type
        """

    async def graph_search(self, query: str, depth: int = 1, top_k: int = 10) -> tuple[str, list[dict[str, Any]]]:
        clean_query = re.sub(r"\s+", " ", str(query or "")).strip()
        if not clean_query:
            return "", []
        depth = max(1, min(int(depth), 4))

        query_embedding = await self.llm.get_embedding(clean_query)
        seed_top_k = max(1, min(max(1, top_k - max(0, RAGConfig.GRAPH_SEED_RESERVE)), RAGConfig.GRAPH_SEARCH_LIMIT))
        _, seed_nodes = await self.retrieve(clean_query, top_k=seed_top_k, query_embedding=query_embedding)
        if not seed_nodes:
            return "", []

        collected: dict[str, dict[str, Any]] = {}
        seed_ids: list[str] = []
        parent_scores: dict[str, float] = {}
        for node in seed_nodes:
            node.setdefault("hop_depth", 0)
            if node.get("final_score") is None:
                node["final_score"] = float(node.get("combined_score", node.get("vector_score", 0.0)) or 0.0)
            nid = str(node.get("id", "")).strip()
            if nid:
                seed_ids.append(nid)
                collected[nid] = node
                parent_scores[nid] = float(node["final_score"])
        visited_ids = set(seed_ids)
        frontier_limit = max(1, min(len(seed_ids), RAGConfig.GRAPH_FRONTIER_LIMIT))
        frontier_ids = seed_ids[:frontier_limit]

        step_limit = max(RAGConfig.GRAPH_SEARCH_LIMIT, top_k * 6)
        cypher = self._build_traversal_cypher()
        if not cypher:
            frontier_ids = []

        for hop_index in range(depth):
            if not frontier_ids:
                break
            async with self.neo4j.driver.session() as session:
                res = await session.run(cypher, {"frontier_ids": frontier_ids, "visited_ids": list(visited_ids), "limit": step_limit, "next_edge_score": RAGConfig.NEXT_EDGE_SCORE})  # type: ignore
                raw_candidates = [dict(r) async for r in res]

            if not raw_candidates:
                break

            deduped: dict[str, dict[str, Any]] = {}
            for row in raw_candidates:
                rid = str(row.get("id", "")).strip()
                if not rid:
                    continue
                parent_score = parent_scores.get(str(row.get("src_id") or ""), 1.0)
                raw_edge = max(0.0, min(1.0, float(row.get("edge_score", 0.0) or 0.0)))
                prop_edge = parent_score * raw_edge
                if rid not in deduped or prop_edge > float(deduped[rid].get("edge_score", 0.0)):
                    item = dict(row)
                    item["edge_score"] = prop_edge
                    deduped[rid] = item

            candidates = list(deduped.values())
            if not candidates:
                break

            decay = RAGConfig.HOP_DECAY ** (hop_index + 1)
            scored = await self.score_candidates(
                clean_query,
                candidates,
                top_k=max(top_k, 3),
                query_embedding=query_embedding,
                score_decay=decay,
                hop_depth=hop_index + 1,
            )
            if not scored:
                break

            next_frontier: list[str] = []
            for node in scored:
                nid = str(node.get("id", "")).strip()
                if not nid:
                    continue
                visited_ids.add(nid)
                next_frontier.append(nid)
                f_score = float(node.get("final_score", 0.0))
                parent_scores[nid] = max(parent_scores.get(nid, 0.0), f_score)
                prev = collected.get(nid)
                if prev is None or f_score > prev.get("final_score", 0.0):
                    collected[nid] = node
            frontier_ids = next_frontier[:frontier_limit]

        final_nodes = sorted(collected.values(), key=lambda x: x.get("final_score", x.get("combined_score", 0.0)), reverse=True)[:top_k]
        for node in final_nodes:
            node.pop("body_embedding", None)
        if not final_nodes:
            return "", []
        return build_context_from_nodes(final_nodes), final_nodes

    @staticmethod
    def _dedup_by_document(nodes: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for node in nodes:
            key = str(node.get("title") or node.get("source") or node.get("id") or "").strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(node)
            if len(out) >= top_k:
                break
        return out

    async def _expand_next_window(self, nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        window = max(0, RAGConfig.NEXT_CONTEXT_WINDOW)
        if not nodes or window == 0:
            return nodes
        titles = list({str(n.get("title", "")).strip() for n in nodes if str(n.get("title", "")).strip()})
        if not titles:
            return nodes
        cypher = f"""
            MATCH (c:{self.indexer.chunk_label})
            WHERE c.title IN $titles
            RETURN c.title AS title, c.sent_id AS sent_id, c.text AS text
            ORDER BY c.title, c.sent_id
        """
        async with self.neo4j.driver.session() as session:
            res = await session.run(cypher, {"titles": titles})  # type: ignore
            rows = [dict(r) async for r in res]

        by_title: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_title.setdefault(str(row.get("title", "")), []).append(row)

        expanded: list[dict[str, Any]] = []
        for node in nodes:
            chunks = by_title.get(str(node.get("title", "")), [])
            if len(chunks) > 1:
                sid = int(node.get("sent_id", 0) or 0)
                win_texts = [
                    str(c.get("text", "") or "")
                    for c in chunks
                    if abs(int(c.get("sent_id", 0) or 0) - sid) <= window
                ]
                merged = " ".join(t for t in win_texts if t).strip()
                expanded.append({**node, "text": merged or node.get("text", "")})
            else:
                expanded.append(node)
        return expanded

    async def _generate_bridge_queries(self, query: str, context: str) -> list[str]:
        max_queries = max(0, RAGConfig.BRIDGE_QUERY_COUNT)
        if not query or not context or max_queries == 0:
            return []
        messages = [
            {"role": "user", "content": BRIDGE_EXPANSION_PROMPT.format(query=query, context=context)},
            {"role": "user", "content": BRIDGE_EXPANSION_FORMAT},
        ]
        data = await self.llm.generate_json(messages, apply_default_sampling=False)
        raw_queries = data.get("follow_up_queries", [])
        if not isinstance(raw_queries, list):
            raise ValueError(f"Expected list for 'follow_up_queries', got {type(raw_queries).__name__}")
        unique: list[str] = []
        seen = {normalize_term(query)}
        for item in raw_queries:
            if not isinstance(item, str):
                continue
            norm = normalize_term(item)
            if norm and norm not in seen:
                seen.add(norm)
                unique.append(item.strip())
        return unique[:max_queries]

    async def bridge_graph_search(self, query: str, depth: int = 1, top_k: int = 10) -> tuple[str, list[dict[str, Any]]]:
        pool_k = max(top_k, RAGConfig.BRIDGE_POOL_LIMIT)
        if depth > 0:
            _, p1_raw = await self.graph_search(query, depth=depth, top_k=pool_k)
        else:
            _, p1_raw = await self.retrieve(query, top_k=pool_k)
        p1_dedup = self._dedup_by_document(p1_raw, top_k=top_k)
        if not p1_dedup:
            return "", []

        ctx_k = max(1, min(len(p1_dedup), RAGConfig.BRIDGE_CONTEXT_TOP_K))
        top_nodes = await self._expand_next_window(p1_dedup[:ctx_k])
        follow_ups = await self._generate_bridge_queries(query, build_context_from_nodes(top_nodes))

        if follow_ups:
            followup_k = max(top_k, RAGConfig.BRIDGE_FOLLOWUP_LIMIT)
            if depth > 0:
                p2_batches = await asyncio.gather(
                    *[self.graph_search(fq, depth=depth, top_k=followup_k) for fq in follow_ups]
                )
            else:
                p2_batches = await asyncio.gather(
                    *[self.retrieve(fq, top_k=followup_k) for fq in follow_ups]
                )
            k_rrf = float(max(1, RAGConfig.BRIDGE_RRF_K))
            w_bridge = float(RAGConfig.BRIDGE_FOLLOWUP_WEIGHT)
            p1_scores: dict[str, float] = {}
            p2_max: dict[str, float] = {}
            node_by_key: dict[str, dict[str, Any]] = {}

            for rank, nd in enumerate(p1_dedup):
                key = str(nd.get("title") or nd.get("source") or nd.get("id") or "").strip().lower()
                if not key:
                    continue
                p1_scores[key] = 1.0 / (k_rrf + rank)
                node_by_key[key] = nd

            for _, batch_nodes in p2_batches:
                for rank, nd in enumerate(self._dedup_by_document(batch_nodes, top_k=top_k)):
                    key = str(nd.get("title") or nd.get("source") or nd.get("id") or "").strip().lower()
                    if not key:
                        continue
                    score = w_bridge / (k_rrf + rank)
                    if score > p2_max.get(key, 0.0):
                        p2_max[key] = score
                    if key not in node_by_key:
                        node_by_key[key] = nd

            ranked_keys = sorted(
                node_by_key.keys(),
                key=lambda k: p1_scores.get(k, 0.0) + p2_max.get(k, 0.0),
                reverse=True,
            )[:top_k]
            final_nodes = await self._expand_next_window([node_by_key[k] for k in ranked_keys])
        else:
            final_nodes = await self._expand_next_window(p1_dedup)

        if not final_nodes:
            return "", []
        return build_context_from_nodes(final_nodes), final_nodes
