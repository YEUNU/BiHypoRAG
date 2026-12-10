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
import types
from pathlib import Path

import numpy as np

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
        import requests
        from requests.adapters import HTTPAdapter

        self._sess = requests.Session()
        adapter = HTTPAdapter(pool_maxsize=128, pool_connections=16)
        self._sess.mount("http://", adapter)
        self._sess.mount("https://", adapter)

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
            r = self._sess.post(
                f"{self.base_url}/embeddings",
                json={"model": self.model, "input": batch, "encoding_format": "float"},
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=180,
            )
            r.raise_for_status()
            for item in r.json()["data"]:
                out.append(item["embedding"])

        arr = np.asarray(out, dtype=np.float32)
        return arr[0] if single else arr


def _install_openai_patches() -> None:
    """Apply input/output length bounds and strict JSON parsing to third_party/HopRAG/tool.py."""
    import tool

    max_output = 512
    max_input_chars = 3000
    orig_get_chat_completion = tool._get_chat_completion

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
            return orig_get_chat_completion(
                messages,
                return_json=return_json,
                model=model,
                max_tokens=min(max_tokens, max_output),
                keys=keys,
            )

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
                res = orig_get_chat_completion(
                    attempt_messages,
                    return_json=return_json,
                    model=model,
                    max_tokens=min(max_tokens, max_output),
                    keys=keys,
                )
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
                lower_map = {str(k).lower(): v for k, v in obj.items()}
                if all(str(k).lower() in lower_map for k in keys):
                    return (*[lower_map[str(k).lower()] for k in keys], chat_history)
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


def _patch_hopbuilder_for_pandas2() -> None:
    import HopBuilder

    if getattr(HopBuilder.QABuilder.create_edge, "_patched_for_pandas2", False):
        return

    import inspect
    import textwrap
    import pandas as pd

    src = textwrap.dedent(inspect.getsource(HopBuilder.QABuilder.create_edge))
    replacements = [
        (
            "cartesian1['keywords_both']=cartesian1.apply(lambda x:x['keywords_x'].union(x['keywords_y']),axis=1)",
            "cartesian1['keywords_both']=[set(kx).union(set(ky)) for kx,ky in zip(cartesian1['keywords_x'],cartesian1['keywords_y'])]",
        ),
        (
            "cartesian2['keywords_both']=cartesian2.apply(lambda x:x['keywords_x'].union(x['keywords_y']),axis=1)",
            "cartesian2['keywords_both']=[set(kx).union(set(ky)) for kx,ky in zip(cartesian2['keywords_x'],cartesian2['keywords_y'])]",
        ),
    ]
    for old, new in replacements:
        if old not in src:
            raise RuntimeError(f"HopBuilder.create_edge source pattern not found: {old[:60]}...")
        src = src.replace(old, new)

    namespace = dict(HopBuilder.__dict__)
    namespace.update({"pd": pd})
    exec(compile(src, "<hop_create_edge_patched>", "exec"), namespace)
    patched = namespace["create_edge"]
    patched._patched_for_pandas2 = True  # type: ignore[attr-defined]
    HopBuilder.QABuilder.create_edge = patched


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
    data = []
    for (node_id, doc_id), qdict in node2questiondict.items():
        for question_label, tuplelist in qdict.items():
            for qi, tup in enumerate(tuplelist):
                question, keywords, emb = tup
                data.append({
                    "doc_id": doc_id,
                    "node_id": node_id,
                    "question_label": question_label,
                    "question_id": qi,
                    "embedding": np.asarray(emb, dtype=np.float32),
                    "question": question,
                    "keywords": keywords,
                })

    if not data:
        return pd.DataFrame(), pd.DataFrame()

    df = pd.DataFrame(data)
    answerable_df = df[df["question_label"] == "answerable"].reset_index(drop=True)
    pending_df = df[df["question_label"] == "pending"].reset_index(drop=True)
    if len(answerable_df) == 0 or len(pending_df) == 0:
        return pd.DataFrame(), answerable_df

    pending_emb = np.stack(pending_df["embedding"].values).astype(np.float32)
    answerable_emb = np.stack(answerable_df["embedding"].values).astype(np.float32)
    actual_k = min(top_k, len(answerable_df))
    best_a_idx = np.empty((len(pending_df), actual_k), dtype=np.int32)
    best_a_scores = np.empty((len(pending_df), actual_k), dtype=np.float32)

    for i in range(0, len(pending_df), chunk_size):
        chunk = pending_emb[i : i + chunk_size]
        sims = (chunk @ answerable_emb.T).astype(np.float32)
        if actual_k < sims.shape[1]:
            idx = np.argpartition(sims, -actual_k, axis=1)[:, -actual_k:]
        else:
            idx = np.tile(np.arange(sims.shape[1]), (sims.shape[0], 1))
        scores = np.take_along_axis(sims, idx, axis=1)
        best_a_idx[i : i + chunk_size] = idx
        best_a_scores[i : i + chunk_size] = scores

    p_nids = pending_df["node_id"].values
    p_dids = pending_df["doc_id"].values
    p_qs = pending_df["question"].values
    p_kws = pending_df["keywords"].values
    p_embs = pending_df["embedding"].values
    a_nids = answerable_df["node_id"].values
    a_dids = answerable_df["doc_id"].values
    a_qs = answerable_df["question"].values
    a_kws = answerable_df["keywords"].values

    edge_rows = []
    for pi in range(len(pending_df)):
        p_nid = p_nids[pi]
        for rank in range(actual_k):
            ai = int(best_a_idx[pi, rank])
            a_nid = a_nids[ai]
            if a_nid == p_nid:
                continue
            union_kw = (p_kws[pi] | a_kws[ai]) if (p_kws[pi] or a_kws[ai]) else set()
            sparse_sim = len(p_kws[pi] & a_kws[ai]) / len(union_kw) if union_kw else 0.0
            edge_rows.append({
                "node_id_x": int(p_nid),
                "node_id_y": int(a_nid),
                "doc_id_x": p_dids[pi],
                "doc_id_y": a_dids[ai],
                "question_x": p_qs[pi],
                "question_y": a_qs[ai],
                "keywords_both": union_kw,
                "embedding_x": p_embs[pi],
                "similarity": float(best_a_scores[pi, rank]) + sparse_sim,
            })

    if not edge_rows:
        return pd.DataFrame(), answerable_df

    cartesian = pd.DataFrame(edge_rows)
    idx1 = cartesian.groupby("question_x")["similarity"].idxmax()
    cartesian1 = cartesian.loc[idx1].sort_values("similarity", ascending=False).drop_duplicates(
        subset=["node_id_x", "node_id_y"], keep="first"
    )
    cartesian2 = (
        cartesian[cartesian["doc_id_x"] != cartesian["doc_id_y"]]
        .sort_values(["question_x", "similarity"], ascending=[True, False])
        .groupby("question_x").head(2)
        .sort_values("similarity", ascending=False)
        .drop_duplicates(subset=["node_id_x", "node_id_y"], keep="first")
    )

    cols = ["node_id_x", "question_y", "keywords_both", "embedding_x", "node_id_y", "similarity"]
    edges_df = pd.concat([cartesian1[cols], cartesian2[cols]], ignore_index=True).drop_duplicates(
        subset=["node_id_x", "node_id_y"], keep="first"
    )
    used_q = set(cartesian1["question_y"].tolist()) | set(cartesian2["question_y"].tolist())
    abstract2chunk_df = answerable_df[~answerable_df["question"].isin(used_q)]
    return edges_df, abstract2chunk_df


def _patch_create_edge_batched() -> None:
    import HopBuilder

    if getattr(HopBuilder.QABuilder.create_edge, "_patched_edge_batched", False):
        return

    orig_create_edge = HopBuilder.QABuilder.create_edge
    batch_size = max(1, RAGConfig.HOPRAG_EDGE_BATCH)

    class _NullSession:
        def run(self, *_a, **_kw):
            return iter([])

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    class _NullDriver:
        def session(self):
            return _NullSession()

    def _batched_create_edge(self, node2questiondict, docid2nodes):
        import config as hop_config

        if self.driver is None:
            from neo4j import GraphDatabase

            self.driver = GraphDatabase.driver(
                hop_config.neo4j_url,
                auth=(hop_config.neo4j_user, hop_config.neo4j_password),
                database=hop_config.neo4j_dbname,
            )

        real_driver = self.driver
        if len(node2questiondict) > RAGConfig.HOPRAG_EDGE_CHUNK_LIMIT:
            self.edges, self.abstract2chunk = _edges_via_chunked_topk(node2questiondict, docid2nodes)
        else:
            self.driver = _NullDriver()
            try:
                orig_create_edge(self, node2questiondict, docid2nodes)
            finally:
                self.driver = real_driver

        edge_name = hop_config.edge_name
        p2a_query = (
            f"UNWIND $rows AS row MATCH (a), (b) WHERE id(a) = row.id1 AND id(b) = row.id2 "
            f"CREATE (a)-[r:{edge_name} {{keywords: row.keywords, embed: row.embed, question: row.question}}]->(b)"
        )
        a2a_query = (
            f"UNWIND $rows AS row MATCH (a), (b) WHERE id(a) = row.abstract_id AND id(b) = row.id2 "
            f"CREATE (a)-[r:{edge_name} {{keywords: row.keywords, embed: row.embed, question: row.question}}]->(b)"
        )

        if self.edges is not None and len(self.edges) > 0:
            p2a_rows = [
                {
                    "id1": int(row["node_id_x"]),
                    "id2": int(row["node_id_y"]),
                    "keywords": sorted(list(row["keywords_both"])),
                    "embed": row["embedding_x"].tolist() if hasattr(row["embedding_x"], "tolist") else row["embedding_x"],
                    "question": row["question_y"],
                }
                for _, row in self.edges.iterrows()
            ]
            with self.driver.session() as session:
                for i in range(0, len(p2a_rows), batch_size):
                    session.run(p2a_query, {"rows": p2a_rows[i : i + batch_size]})

        if self.abstract2chunk is not None and len(self.abstract2chunk) > 0:
            a2a_rows = [
                {
                    "abstract_id": int(docid2nodes[row["doc_id"]][0]),
                    "id2": int(row["node_id"]),
                    "keywords": sorted(list(row["keywords"])),
                    "embed": row["embedding"].tolist() if hasattr(row["embedding"], "tolist") else row["embedding"],
                    "question": row["question"],
                }
                for _, row in self.abstract2chunk.iterrows()
            ]
            with self.driver.session() as session:
                for i in range(0, len(a2a_rows), batch_size):
                    session.run(a2a_query, {"rows": a2a_rows[i : i + batch_size]})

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

    _patch_hopbuilder_for_pandas2()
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
        f"CREATE (n:{builder.label} {{text: row.text, keywords: row.keywords, embed: row.embed}}) "
        f"RETURN id(n)"
    )
    backfill_cypher = "UNWIND $rows AS row MATCH (n) WHERE id(n) = row.id SET n.source = row.source"
    node_batch_size = max(1, RAGConfig.HOPRAG_NODE_BATCH)

    corpus_n2q: dict = {}
    corpus_docid2nodes: dict = {}
    backfill_pairs: list = []

    for doc_id in sorted(doc_list):
        pkl_file = per_doc_dir / (doc_id + ".pkl")
        if not pkl_file.exists():
            raise FileNotFoundError(f"HopRAG Stage 2 missing per-doc cache: {pkl_file}")
        with open(pkl_file, "rb") as fh:
            _local_nodes, local_n2q = pickle.load(fh)

        rows = []
        key_order = []
        for (_fake_id, did), (node, questiondict) in local_n2q.items():
            embed = node["embed"].tolist() if hasattr(node["embed"], "tolist") else node["embed"]
            rows.append({"text": node["text"], "keywords": node["keywords"], "embed": embed})
            key_order.append((did, questiondict))

        if not rows:
            continue

        real_ids: list[int] = []
        with builder.driver.session() as session:
            for i in range(0, len(rows), node_batch_size):
                batch = rows[i : i + node_batch_size]
                batch_ids = [r[0] for r in session.run(unwind_insert, {"rows": batch})]
                if len(batch_ids) != len(batch):
                    raise RuntimeError(f"HopRAG UNWIND returned {len(batch_ids)} IDs for batch of {len(batch)}")
                real_ids.extend(batch_ids)

        doc_title = _extract_doc_title(staged_input / doc_id)
        for (did, questiondict), real_id in zip(key_order, real_ids, strict=True):
            corpus_n2q[(real_id, did)] = questiondict
            corpus_docid2nodes.setdefault(did, []).append(real_id)
            backfill_pairs.append({"id": int(real_id), "source": doc_title})

    if backfill_pairs:
        with builder.driver.session() as s:
            for i in range(0, len(backfill_pairs), node_batch_size):
                s.run(backfill_cypher, {"rows": backfill_pairs[i : i + node_batch_size]})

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
