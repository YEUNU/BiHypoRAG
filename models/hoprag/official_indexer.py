"""HopRAG indexing wired to configured OpenAI-compatible endpoints and Neo4j."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import types
from pathlib import Path

import httpx
import numpy as np
import openai

from core.config import RAGConfig

logger = logging.getLogger("BiHypoRAG")

_HOPRAG_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "HopRAG"
_OUTPUT_ROOT = Path(RAGConfig.HOPRAG_OUTPUT_ROOT)


def output_dir_for(corpus_tag: str) -> Path:
    return (_OUTPUT_ROOT / corpus_tag).resolve()


def cache_dir_for(corpus_tag: str) -> Path:
    return (_OUTPUT_ROOT / corpus_tag / "_cache").resolve()


def input_dir_for(corpus_tag: str) -> Path:
    return (_OUTPUT_ROOT / corpus_tag / "_input").resolve()


def _stage_input_files(dataset_path: str, corpus_tag: str) -> tuple[Path, list[str]]:
    src_root = Path(dataset_path)
    if not src_root.exists():
        raise FileNotFoundError(f"dataset_path not found: {dataset_path}")

    files = sorted(p for p in src_root.iterdir() if p.suffix in (".txt", ".md"))
    staged = input_dir_for(corpus_tag)
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir(parents=True)

    for fp in files:
        dest = staged / fp.name
        try:
            os.link(fp, dest)
        except OSError:
            shutil.copy2(fp, dest)

    names = [fp.name for fp in files]
    logger.info("HopRAG staging: %d files materialized at %s", len(names), staged)
    return staged, names


class _EmbedClient:
    """Drop-in replacement for SentenceTransformer.encode() backed by the embedding endpoint."""

    def __init__(self, base_url: str, model: str, dim: int, api_key: str = "EMPTY"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim = dim
        self.api_key = api_key or "EMPTY"
        self._tls = threading.local()

    def _get_session(self, reset: bool = False):
        import requests
        from requests.adapters import HTTPAdapter

        sess = getattr(self._tls, "sess", None)
        if reset and sess is not None:
            try:
                sess.close()
            except Exception:
                pass
            sess = None
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_maxsize=32, pool_connections=8)
            sess.mount("http://", adapter)
            sess.mount("https://", adapter)
            self._tls.sess = sess
        return sess

    def _post_embeddings(self, batch: list[str]) -> list[list[float]]:
        import requests

        max_retries = max(1, RAGConfig.LLM_MAX_RETRIES)
        for attempt in range(max_retries):
            sess = self._get_session(reset=(attempt > 0))
            try:
                r = sess.post(
                    f"{self.base_url}/embeddings",
                    json={"model": self.model, "input": batch, "encoding_format": "float"},
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=180,
                )
                if r.status_code >= 500 or r.status_code == 429:
                    r.raise_for_status()
                r.raise_for_status()
                return [item["embedding"] for item in r.json()["data"]]
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if isinstance(exc, requests.HTTPError) and status is not None and status < 500 and status != 429:
                    raise
                if attempt + 1 >= max_retries:
                    raise
                delay = RAGConfig.LLM_RETRY_DELAY * (2 ** attempt)
                logger.warning(
                    "HopRAG embedding request error (%s), retrying in %.1fs (%d/%d)",
                    type(exc).__name__,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(delay)
        raise RuntimeError("Unreachable embedding retry exit")

    def encode(self, documents, normalize_embeddings: bool = True, device=None):
        _ = normalize_embeddings, device
        if documents is None:
            return np.zeros((0, self.dim), dtype=np.float32)
        if isinstance(documents, str):
            single = True
            documents = [documents]
        else:
            single = False
        if not documents:
            return np.zeros((0, self.dim), dtype=np.float32)

        chunk = 64
        out = []
        for i in range(0, len(documents), chunk):
            batch = documents[i : i + chunk]
            out.extend(self._post_embeddings(batch))

        arr = np.asarray(out, dtype=np.float32)
        return arr[0] if single else arr


def _install_openai_patches() -> None:
    """Apply input/output length bounds and strict JSON parsing to third_party/HopRAG/tool.py."""
    import tool

    max_output = RAGConfig.HOPRAG_MAX_OUTPUT_TOKENS
    max_input_chars = RAGConfig.HOPRAG_MAX_INPUT_CHARS
    orig_get_chat_completion = tool._get_chat_completion

    retry_errors = (
        httpx.TimeoutException,
        httpx.ConnectError,
        openai.APITimeoutError,
        openai.APIConnectionError,
        openai.RateLimitError,
        openai.InternalServerError,
    )

    def _call_with_transient_retry(attempt_messages, return_json, model, max_tokens, keys):
        max_retries = max(1, RAGConfig.LLM_MAX_RETRIES)
        for t_attempt in range(max_retries):
            try:
                return orig_get_chat_completion(
                    attempt_messages,
                    return_json=return_json,
                    model=model,
                    max_tokens=min(max_tokens, max_output),
                    keys=keys,
                )
            except retry_errors as exc:
                if t_attempt + 1 >= max_retries:
                    raise
                delay = RAGConfig.LLM_RETRY_DELAY * (2 ** t_attempt)
                logger.warning(
                    "HopRAG transient API error (%s), retrying in %.1fs (%d/%d)",
                    type(exc).__name__,
                    delay,
                    t_attempt + 1,
                    max_retries,
                )
                time.sleep(delay)

    def _parse_json_strict(text: str):
        cleaned = str(text or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
        return json.loads(cleaned)

    def _capped_get_chat_completion(chat, return_json=True, model=None, max_tokens=4096, keys=None):
        messages = list(chat)
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                text = messages[i].get("content", "")
                if len(text) > max_input_chars:
                    messages[i] = {**messages[i], "content": text[:max_input_chars]}
                break
        if not (return_json and keys):
            return _call_with_transient_retry(messages, return_json, model, max_tokens, keys)

        attempts = max(1, RAGConfig.RETRY_COUNT)
        for attempt in range(attempts):
            attempt_messages = list(messages)
            if attempt > 0:
                attempt_messages.append(
                    {
                        "role": "user",
                        "content": f"Output ONLY one valid JSON object containing the exact key(s): {keys!r}.",
                    }
                )
            try:
                res = _call_with_transient_retry(attempt_messages, return_json, model, max_tokens, keys)
            except (json.JSONDecodeError, ValueError, TypeError):
                if attempt + 1 >= attempts:
                    raise
                continue
            if (
                isinstance(res, tuple)
                and len(res) == len(keys) + 1
                and all(v is not None for v in res[:-1])
            ):
                return res
            chat_history = res[-1] if isinstance(res, tuple) and res else None
            assistant_text = (
                chat_history[-1].get("content", "")
                if isinstance(chat_history, list) and chat_history and isinstance(chat_history[-1], dict)
                else ""
            )
            try:
                obj = _parse_json_strict(assistant_text)
            except (json.JSONDecodeError, ValueError, TypeError):
                obj = None
            if isinstance(obj, dict):
                lower_map = {str(k).strip().lower(): v for k, v in obj.items()}
                if all(str(k).strip().lower() in lower_map for k in keys):
                    return (*[lower_map[str(k).strip().lower()] for k in keys], chat_history)
        raise ValueError(f"HopRAG JSON response missing required keys {keys!r}")

    tool._get_chat_completion = _capped_get_chat_completion
    tool.txt2obj = _parse_json_strict

    orig_openai = getattr(tool, "OpenAI", None)
    if orig_openai is not None:
        client_cache: dict[tuple[str, str], object] = {}
        cache_lock = threading.Lock()

        def _cached_openai(*args, **kwargs):
            key = (str(kwargs.get("base_url", "")), str(kwargs.get("api_key", "")))
            with cache_lock:
                if key not in client_cache:
                    client_cache[key] = orig_openai(*args, **kwargs)
                return client_cache[key]

        tool.OpenAI = _cached_openai


def _install_optional_stubs() -> None:
    if "torch" not in sys.modules:
        import contextlib
        torch_mod = types.ModuleType("torch")
        torch_mod.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
        torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)  # type: ignore[attr-defined]
        sys.modules["torch"] = torch_mod
    if "paddlenlp" not in sys.modules:
        m = types.ModuleType("paddlenlp")
        m.Taskflow = lambda *_a, **_kw: (lambda _t: [])  # type: ignore[attr-defined]
        sys.modules["paddlenlp"] = m
    if "sentence_transformers" not in sys.modules:
        m = types.ModuleType("sentence_transformers")

        class _ST:
            def __init__(self, *_a, **_kw):
                pass

            def encode(self, docs, **_kw):
                dim = RAGConfig.EMBEDDING_DIMENSIONS
                return [0.0] * dim if isinstance(docs, str) else [[0.0] * dim for _ in docs]

        m.SentenceTransformer = _ST  # type: ignore[attr-defined]
        sys.modules["sentence_transformers"] = m
    if "modelscope" not in sys.modules:
        m = types.ModuleType("modelscope")

        class _Dummy:
            @classmethod
            def from_pretrained(cls, *_a, **_kw):
                return cls()

            def eval(self):
                return self

            def to(self, *_a, **_kw):
                return self

            @property
            def device(self):
                return "cpu"

            def __call__(self, *_a, **_kw):
                return types.SimpleNamespace(logits=[0.0])

        m.AutoModelForCausalLM = _Dummy  # type: ignore[attr-defined]
        m.AutoModelForSequenceClassification = _Dummy  # type: ignore[attr-defined]
        m.AutoTokenizer = _Dummy  # type: ignore[attr-defined]
        sys.modules["modelscope"] = m


_SPACY_NLP = None
_KEEP_POS = {"NOUN", "PROPN", "VERB", "ADJ", "NUM"}


def _spacy_ner_eng(text: str) -> list[str]:
    global _SPACY_NLP
    if _SPACY_NLP is None:
        import spacy

        _SPACY_NLP = spacy.load("en_core_web_sm", disable=["parser"])
    doc = _SPACY_NLP(str(text or ""))
    seen = set()
    out = []
    for tok in doc:
        if tok.is_punct or tok.is_space or tok.is_stop or tok.pos_ not in _KEEP_POS:
            continue
        lemma = tok.lemma_.lower().strip()
        if len(lemma) < 2 or lemma in seen:
            continue
        seen.add(lemma)
        out.append(lemma)
    return out


def _patch_create_nodes_offline_parallel() -> None:
    import HopBuilder
    from concurrent.futures import ThreadPoolExecutor, as_completed as _as_completed
    from tqdm import tqdm as _tqdm

    if getattr(HopBuilder.QABuilder.create_nodes_offline, "_patched_parallel", False):
        return

    doc_workers = max(1, RAGConfig.HOPRAG_DOC_WORKERS)

    def _parallel_create_nodes_offline(self, docs_dir, start_index=0, span=100):
        import pickle

        docs_pool = sorted(os.listdir(docs_dir))
        per_doc_dir = Path(docs_dir).parent / "_cache" / "docs"
        per_doc_dir.mkdir(parents=True, exist_ok=True)

        docid2nodes: dict = {}
        cached_doc_ids: set = set()
        for ids_file in sorted(per_doc_dir.glob("*.ids")):
            doc_id = ids_file.stem
            with open(ids_file, encoding="utf-8") as fh:
                docid2nodes[doc_id] = json.load(fh)
            cached_doc_ids.add(doc_id)

        docs_to_process = [
            d for d in docs_pool[start_index : start_index + span]
            if d not in self.done and d not in cached_doc_ids
        ]

        id_lock = threading.Lock()
        max_cached_id = max((max(v) for v in docid2nodes.values() if v), default=0)
        counter = [max(start_index * 50, max_cached_id)]

        def _process_one(doc_id: str):
            with open(os.path.join(docs_dir, doc_id), "r", encoding="utf-8") as fh:
                doc = fh.read()
            sentence2node = self.get_single_doc_qa(doc)
            local_nodes = []
            local_n2q = {}
            for _text, tup in sentence2node.items():
                node = {"text": tup[0], "keywords": sorted(list(tup[1])), "embed": tup[2]}
                with id_lock:
                    counter[0] += 1
                    node_id = counter[0]
                local_n2q[(node_id, doc_id)] = (node, tup[3])
                local_nodes.append(node_id)

            cache_file = per_doc_dir / (doc_id + ".pkl")
            tmp_file = per_doc_dir / (doc_id + ".pkl.tmp")
            with open(tmp_file, "wb") as fh:
                pickle.dump((local_nodes, local_n2q), fh)
            tmp_file.rename(cache_file)

            ids_file = per_doc_dir / (doc_id + ".ids")
            ids_tmp = per_doc_dir / (doc_id + ".ids.tmp")
            with open(ids_tmp, "w", encoding="utf-8") as fh:
                json.dump(local_nodes, fh)
            ids_tmp.rename(ids_file)
            return doc_id, local_nodes

        with ThreadPoolExecutor(max_workers=doc_workers) as pool:
            futures = {pool.submit(_process_one, d): d for d in docs_to_process}
            for fut in _tqdm(_as_completed(futures), total=len(futures), desc="create_nodes_parallel"):
                doc_id, nodes = fut.result()
                docid2nodes[doc_id] = nodes

        return docid2nodes, {}

    _parallel_create_nodes_offline._patched_parallel = True  # type: ignore[attr-defined]
    HopBuilder.QABuilder.create_nodes_offline = _parallel_create_nodes_offline


def _edges_via_chunked_topk(
    node2questiondict: dict,
    docid2nodes: dict,
    top_k: int = RAGConfig.HOPRAG_EDGE_TOP_K,
    chunk_size: int = RAGConfig.HOPRAG_EDGE_CHUNK_SIZE,
):
    import pandas as pd

    _ = docid2nodes
    p_nids: list[int] = []
    p_dids: list = []
    p_qs: list[str] = []
    p_kws: list[set] = []
    p_embs_list: list[np.ndarray] = []

    a_nids: list[int] = []
    a_dids: list = []
    a_qs: list[str] = []
    a_kws: list[set] = []
    a_embs_list: list[np.ndarray] = []

    for (node_id, doc_id), qdict in node2questiondict.items():
        for question_label, tuplelist in qdict.items():
            if question_label == "pending":
                for question, keywords, emb in tuplelist:
                    p_nids.append(int(node_id))
                    p_dids.append(doc_id)
                    p_qs.append(question)
                    p_kws.append(set(keywords))
                    p_embs_list.append(np.asarray(emb, dtype=np.float32))
            elif question_label == "answerable":
                for question, keywords, emb in tuplelist:
                    a_nids.append(int(node_id))
                    a_dids.append(doc_id)
                    a_qs.append(question)
                    a_kws.append(set(keywords))
                    a_embs_list.append(np.asarray(emb, dtype=np.float32))

    edge_cols = ["node_id_x", "question_y", "keywords_both", "embedding_x", "node_id_y", "similarity"]
    a2c_cols = ["doc_id", "node_id", "question", "keywords", "embedding"]

    if not a_embs_list:
        return pd.DataFrame(columns=edge_cols), pd.DataFrame(columns=a2c_cols)

    answerable_emb = np.stack(a_embs_list).astype(np.float32, copy=False)
    a_embs_list.clear()

    if not p_embs_list:
        abstract2chunk_df = pd.DataFrame(
            {
                "doc_id": a_dids,
                "node_id": a_nids,
                "question": a_qs,
                "keywords": a_kws,
                "embedding": [answerable_emb[ai] for ai in range(len(a_nids))],
            },
            columns=a2c_cols,
        )
        return pd.DataFrame(columns=edge_cols), abstract2chunk_df

    pending_emb = np.stack(p_embs_list).astype(np.float32, copy=False)
    p_embs_list.clear()

    n_pending = len(p_nids)
    n_answerable = len(a_nids)
    actual_k = min(top_k, n_answerable)

    best1_by_q: dict[str, tuple[float, int, int]] = {}
    best2_by_q: dict[str, list[tuple[float, int, int]]] = {}

    for start in range(0, n_pending, chunk_size):
        end = min(start + chunk_size, n_pending)
        chunk = pending_emb[start:end]
        sims = (chunk @ answerable_emb.T).astype(np.float32, copy=False)
        if actual_k < n_answerable:
            idx = np.argpartition(sims, -actual_k, axis=1)[:, -actual_k:]
        else:
            idx = np.broadcast_to(np.arange(n_answerable, dtype=np.int32), (end - start, n_answerable))

        for local_r in range(end - start):
            pi = start + local_r
            p_nid = p_nids[pi]
            p_did = p_dids[pi]
            p_q = p_qs[pi]
            p_kw = p_kws[pi]
            row_sims = sims[local_r]
            for ai_raw in idx[local_r]:
                ai = int(ai_raw)
                if a_nids[ai] == p_nid:
                    continue
                a_kw = a_kws[ai]
                union_len = len(p_kw | a_kw)
                sparse_sim = (len(p_kw & a_kw) / union_len) if union_len else 0.0
                sim = float(row_sims[ai]) + sparse_sim

                prev = best1_by_q.get(p_q)
                if prev is None or sim > prev[0]:
                    best1_by_q[p_q] = (sim, pi, ai)

                if p_did != a_dids[ai]:
                    lst = best2_by_q.get(p_q)
                    if lst is None:
                        best2_by_q[p_q] = [(sim, pi, ai)]
                    elif len(lst) < 2 or sim > lst[-1][0]:
                        lst.append((sim, pi, ai))
                        lst.sort(key=lambda item: item[0], reverse=True)
                        if len(lst) > 2:
                            lst.pop()
        del chunk, sims, idx

    if not best1_by_q and not best2_by_q:
        abstract2chunk_df = pd.DataFrame(
            {
                "doc_id": a_dids,
                "node_id": a_nids,
                "question": a_qs,
                "keywords": a_kws,
                "embedding": [answerable_emb[ai] for ai in range(n_answerable)],
            },
            columns=a2c_cols,
        )
        return pd.DataFrame(columns=edge_cols), abstract2chunk_df

    def _dedup_edges(items: list[tuple[float, int, int]]) -> list[tuple[float, int, int]]:
        items.sort(key=lambda x: x[0], reverse=True)
        seen: set[tuple[int, int]] = set()
        out: list[tuple[float, int, int]] = []
        for item in items:
            pair = (p_nids[item[1]], a_nids[item[2]])
            if pair not in seen:
                seen.add(pair)
                out.append(item)
        return out

    edges1 = _dedup_edges(list(best1_by_q.values()))
    edges2 = _dedup_edges([item for lst in best2_by_q.values() for item in lst])

    seen_final: set[tuple[int, int]] = set()
    final_edges: list[tuple[float, int, int]] = []
    for item in edges1 + edges2:
        pair = (p_nids[item[1]], a_nids[item[2]])
        if pair not in seen_final:
            seen_final.add(pair)
            final_edges.append(item)

    edges_df = pd.DataFrame(
        {
            "node_id_x": [p_nids[pi] for _, pi, _ in final_edges],
            "question_y": [a_qs[ai] for _, _, ai in final_edges],
            "keywords_both": [p_kws[pi] | a_kws[ai] for _, pi, ai in final_edges],
            "embedding_x": [pending_emb[pi] for _, pi, _ in final_edges],
            "node_id_y": [a_nids[ai] for _, _, ai in final_edges],
            "similarity": [sim for sim, _, _ in final_edges],
        },
        columns=edge_cols,
    )

    used_q = {a_qs[ai] for _, _, ai in edges1} | {a_qs[ai] for _, _, ai in edges2}
    unused_ai = [ai for ai, q in enumerate(a_qs) if q not in used_q]
    abstract2chunk_df = pd.DataFrame(
        {
            "doc_id": [a_dids[ai] for ai in unused_ai],
            "node_id": [a_nids[ai] for ai in unused_ai],
            "question": [a_qs[ai] for ai in unused_ai],
            "keywords": [a_kws[ai] for ai in unused_ai],
            "embedding": [answerable_emb[ai] for ai in unused_ai],
        },
        columns=a2c_cols,
    )
    return edges_df, abstract2chunk_df


def _patch_create_edge_batched() -> None:
    import HopBuilder

    if getattr(HopBuilder.QABuilder.create_edge, "_patched_edge_batched", False):
        return

    batch_size = max(1, RAGConfig.HOPRAG_EDGE_BATCH)

    def _batched_create_edge(self, node2questiondict, docid2nodes):
        import config as hop_config

        if self.driver is None:
            from neo4j import GraphDatabase

            self.driver = GraphDatabase.driver(
                hop_config.neo4j_url,
                auth=(hop_config.neo4j_user, hop_config.neo4j_password),
                database=hop_config.neo4j_dbname,
            )

        self.edges, self.abstract2chunk = _edges_via_chunked_topk(node2questiondict, docid2nodes)

        edge_name = hop_config.edge_name
        p2a_query = (
            f"UNWIND $rows AS row MATCH (a), (b) WHERE id(a) = row.id1 AND id(b) = row.id2 "
            f"CREATE (a)-[r:{edge_name} {{keywords: row.keywords, embed: row.embed, question: row.question}}]->(b)"
        )
        a2a_query = (
            f"UNWIND $rows AS row MATCH (a), (b) WHERE id(a) = row.abstract_id AND id(b) = row.id2 "
            f"CREATE (a)-[r:{edge_name} {{keywords: row.keywords, embed: row.embed, question: row.question}}]->(b)"
        )

        total_p2a = len(self.edges) if self.edges is not None else 0
        total_a2a = len(self.abstract2chunk) if self.abstract2chunk is not None else 0
        logger.info("HopRAG Stage 2 edge insert: p2a=%d, a2a=%d", total_p2a, total_a2a)

        if total_p2a > 0:
            with self.driver.session() as session:
                for i in range(0, total_p2a, batch_size):
                    chunk_df = self.edges.iloc[i : i + batch_size]
                    p2a_rows = [
                        {
                            "id1": int(row["node_id_x"]),
                            "id2": int(row["node_id_y"]),
                            "keywords": sorted(list(row["keywords_both"])),
                            "embed": row["embedding_x"].tolist() if hasattr(row["embedding_x"], "tolist") else row["embedding_x"],
                            "question": row["question_y"],
                        }
                        for _, row in chunk_df.iterrows()
                    ]
                    session.run(p2a_query, {"rows": p2a_rows})

        if total_a2a > 0:
            with self.driver.session() as session:
                for i in range(0, total_a2a, batch_size):
                    chunk_df = self.abstract2chunk.iloc[i : i + batch_size]
                    a2a_rows = [
                        {
                            "abstract_id": int(docid2nodes[row["doc_id"]][0]),
                            "id2": int(row["node_id"]),
                            "keywords": sorted(list(row["keywords"])),
                            "embed": row["embedding"].tolist() if hasattr(row["embedding"], "tolist") else row["embedding"],
                            "question": row["question"],
                        }
                        for _, row in chunk_df.iterrows()
                    ]
                    session.run(a2a_query, {"rows": a2a_rows})

        logger.info("HopRAG Stage 2 edge insert complete: p2a=%d, a2a=%d", total_p2a, total_a2a)

    _batched_create_edge._patched_edge_batched = True  # type: ignore[attr-defined]
    HopBuilder.QABuilder.create_edge = _batched_create_edge


def _setup_hoprag_modules(corpus_tag: str) -> None:
    _install_optional_stubs()
    if str(_HOPRAG_ROOT) not in sys.path:
        sys.path.insert(0, str(_HOPRAG_ROOT))

    import config

    gen_model = RAGConfig.DEFAULT_MODEL
    config.local_base = RAGConfig.VLLM_URL
    config.local_key = RAGConfig.VLLM_API_KEY
    config.local_model_name = gen_model
    config.query_generator_model = gen_model
    config.traversal_model = gen_model
    config.default_gpt_model = gen_model

    config.embed_model = RAGConfig.EMBEDDING_MODEL
    config.embed_model_dict = {RAGConfig.EMBEDDING_MODEL: "(vllm-served)"}
    config.embed_dim = RAGConfig.EMBEDDING_DIMENSIONS
    config.signal = "\n\n"
    config.max_try_num = max(2, RAGConfig.RETRY_COUNT)
    config.max_thread_num = max(1, RAGConfig.HOPRAG_MAX_THREADS)

    safe = "".join(c if c.isalnum() else "_" for c in corpus_tag)
    config.dataset_name = safe
    config.node_name = f"HO_{safe}"
    config.edge_name = f"HO_{safe}_p2a"
    config.generator_label = f"HO_{safe}_"
    config.node_dense_index_name = f"HO_{safe}_node_dense_idx"
    config.edge_dense_index_name = f"HO_{safe}_edge_dense_idx"
    config.node_sparse_index_name = f"HO_{safe}_node_sparse_idx"
    config.edge_sparse_index_name = f"HO_{safe}_edge_sparse_idx"

    config.create_pending2answerable = (
        "MATCH (a), (b) WHERE id(a) = $id1 AND id(b) = $id2 "
        f"CREATE (a)-[r:{config.edge_name} "
        "{keywords: $keywords, embed: $embed, question: $answerable_question}]->(b)"
    )
    config.create_abstract2answerable = (
        "MATCH (a), (b) WHERE id(a) = $abstract_id AND id(b) = $id2 "
        f"CREATE (a)-[r:{config.edge_name} "
        "{keywords: $keywords, embed: $embed, question: $answerable_question}]->(b)"
    )
    config.deployment_sign = {
        gen_model: {"base": config.local_base, "key": config.local_key},
    }

    _install_openai_patches()

    config.neo4j_url = RAGConfig.NEO4J_URI
    config.neo4j_user = RAGConfig.NEO4J_USER
    config.neo4j_password = RAGConfig.NEO4J_PASSWORD
    config.neo4j_dbname = RAGConfig.NEO4J_DATABASE

    import tool

    embed_client = _EmbedClient(
        RAGConfig.VLLM_EMBED_URL,
        RAGConfig.EMBEDDING_MODEL,
        RAGConfig.EMBEDDING_DIMENSIONS,
        api_key=RAGConfig.VLLM_EMBED_API_KEY,
    )
    tool.load_embed_model = lambda _name: embed_client
    tool.get_ner_eng = _spacy_ner_eng

    def _safe_get_question_list(extract_template, sentences, query_generator):
        result = tool.get_chat_completion(
            [{"role": "user", "content": extract_template.format(sentences=sentences)}],
            keys=["Question List"],
            model=query_generator,
            max_tokens=4096,
        )
        if not isinstance(result, (tuple, list)) or len(result) != 2:
            raise RuntimeError(f"Unexpected HopRAG get_chat_completion result: {result!r}")
        question_list, _ = result
        return question_list or []

    tool.get_question_list = _safe_get_question_list
    import HopBuilder as _hb

    _hb.get_question_list = _safe_get_question_list

    _patch_create_nodes_offline_parallel()
    _patch_create_edge_batched()


def _extract_doc_title(file_path: Path) -> str:
    if file_path.exists():
        first_line = file_path.read_text(encoding="utf-8").splitlines()[0].strip() if file_path.stat().st_size > 0 else ""
        if first_line.startswith(("Title: ", "Document: ")):
            parsed = first_line.split(": ", 1)[1].strip()
            if parsed:
                return parsed
    return file_path.stem


def _run_stage2_streaming(builder, per_doc_dir: Path, staged_input: Path, doc_list: list[str], config) -> None:
    import pickle

    if builder.driver is None:
        from neo4j import GraphDatabase

        builder.driver = GraphDatabase.driver(
            config.neo4j_url,
            auth=(config.neo4j_user, config.neo4j_password),
            database=config.neo4j_dbname,
        )

    unwind_insert = (
        f"UNWIND $rows AS row "
        f"CREATE (n:{builder.label} {{text: row.text, keywords: row.keywords, embed: row.embed, source: row.source}}) "
        f"RETURN id(n)"
    )
    node_batch_size = max(1, RAGConfig.HOPRAG_NODE_BATCH)

    corpus_n2q: dict = {}
    corpus_docid2nodes: dict = {}
    pending_rows: list[dict] = []
    pending_keys: list[tuple] = []

    def _flush_batch(session, chunk_rows: list[dict], chunk_keys: list[tuple]) -> None:
        batch_ids = [r[0] for r in session.run(unwind_insert, {"rows": chunk_rows})]
        if len(batch_ids) != len(chunk_rows):
            raise RuntimeError(f"HopRAG UNWIND returned {len(batch_ids)} IDs for batch of {len(chunk_rows)}")
        for (did, qdict), real_id in zip(chunk_keys, batch_ids, strict=True):
            nid = int(real_id)
            corpus_n2q[(nid, did)] = qdict
            corpus_docid2nodes.setdefault(did, []).append(nid)

    sorted_docs = sorted(doc_list)
    with builder.driver.session() as session:
        for doc_idx, doc_id in enumerate(sorted_docs, start=1):
            pkl_file = per_doc_dir / (doc_id + ".pkl")
            if not pkl_file.exists():
                raise FileNotFoundError(f"HopRAG Stage 2 missing per-doc cache: {pkl_file}")
            with open(pkl_file, "rb") as fh:
                _local_nodes, local_n2q = pickle.load(fh)

            doc_title = _extract_doc_title(staged_input / doc_id)
            for (_fake_id, did), (node, questiondict) in local_n2q.items():
                embed = node["embed"].tolist() if hasattr(node["embed"], "tolist") else node["embed"]
                compact_qd = {
                    ql: [(q, set(kw), np.asarray(emb, dtype=np.float32)) for q, kw, emb in tlist]
                    for ql, tlist in questiondict.items()
                }
                pending_rows.append(
                    {"text": node["text"], "keywords": node["keywords"], "embed": embed, "source": doc_title}
                )
                pending_keys.append((did, compact_qd))

            while len(pending_rows) >= node_batch_size:
                _flush_batch(session, pending_rows[:node_batch_size], pending_keys[:node_batch_size])
                del pending_rows[:node_batch_size]
                del pending_keys[:node_batch_size]

            if doc_idx % 5000 == 0:
                logger.info("HopRAG Stage 2 node insert: %d / %d docs", doc_idx, len(sorted_docs))

        if pending_rows:
            _flush_batch(session, pending_rows, pending_keys)
            pending_rows = []
            pending_keys = []

    if corpus_n2q:
        builder.create_edge(corpus_n2q, corpus_docid2nodes)


def _run_official_index_blocking(dataset_path: str, corpus_tag: str) -> None:
    _setup_hoprag_modules(corpus_tag)

    import HopBuilder
    import config

    staged_input, doc_list = _stage_input_files(dataset_path, corpus_tag)
    cache_dir = cache_dir_for(corpus_tag)
    cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "HopRAG indexing: corpus_tag=%s, %d input files, output=%s, node=%s edge=%s",
        corpus_tag, len(doc_list), output_dir_for(corpus_tag), config.node_name, config.edge_name,
    )

    HopBuilder.main_nodes(
        cache_dir=str(cache_dir),
        docs_dir=str(staged_input),
        label=config.node_name,
        start_index=0,
        span=len(doc_list) + 100,
        offline=True,
    )

    per_doc_dir = cache_dir / "docs"
    if not per_doc_dir.exists() or not any(per_doc_dir.glob("*.pkl")):
        raise FileNotFoundError(f"HopRAG per-doc cache missing at {per_doc_dir}")

    builder = HopBuilder.QABuilder(done=set(), label=config.node_name)
    _run_stage2_streaming(builder, per_doc_dir, staged_input, doc_list, config)
    builder.create_index()
    if builder.driver is not None:
        builder.driver.close()
        builder.driver = None
    logger.info("HopRAG indexing complete for %s", corpus_tag)


async def run_official_index(dataset_path: str, corpus_tag: str) -> None:
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _run_official_index_blocking, dataset_path, corpus_tag)
