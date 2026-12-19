"""Centralized configuration for BiHypoRAG (single source of truth for env vars)."""
import os
from typing import Any
from dotenv import load_dotenv

load_dotenv()


def _env_str(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def _env_bool(key: str, default: bool = False) -> bool:
    raw = os.environ.get(key)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


class RAGConfig:
    # --- Neo4j ---
    NEO4J_URI = _env_str("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER = _env_str("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
    NEO4J_DATABASE = _env_str("NEO4J_DATABASE", "neo4j")
    NEO4J_POOL_SIZE = _env_int("NEO4J_POOL_SIZE", 200)
    NEO4J_POOL_ACQ_TIMEOUT = _env_int("NEO4J_POOL_ACQ_TIMEOUT", 60)
    NEO4J_BATCH_SIZE = _env_int("NEO4J_BATCH_SIZE", 25)
    FULLTEXT_ANALYZER = _env_str("NEO4J_FULLTEXT_ANALYZER", "english")
    RECREATE_TEXT_INDEX = _env_bool("RAG_RECREATE_TEXT_INDEX", False)

    # --- OpenAI-Compatible Generation & Embedding Endpoints ---
    VLLM_URL = _env_str("VLLM_URL", "http://localhost:8000/v1")
    VLLM_API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")
    DEFAULT_MODEL = _env_str("VLLM_SERVED_MODEL_NAME", "generation-model")

    VLLM_EMBED_URL = _env_str("VLLM_EMBED_URL", "http://localhost:8100/v1")
    VLLM_EMBED_API_KEY = os.environ.get("VLLM_EMBED_API_KEY", "EMPTY")
    EMBEDDING_MODEL = _env_str("VLLM_SERVED_EMBED_MODEL_NAME", "qwen3-embedding-4b")

    EMBEDDING_DIMENSIONS = _env_int("NEO4J_VECTOR_DIMENSIONS", 2560)
    MAX_EMBEDDING_LENGTH = _env_int("MAX_EMBEDDING_LENGTH", 32768)
    EMBEDDING_BATCH_SIZE = _env_int("RAG_EMBEDDING_BATCH_SIZE", 128)
    EMBEDDING_QUERY_INSTRUCTION = _env_str(
        "EMBEDDING_QUERY_INSTRUCTION",
        "Given a web search query, retrieve relevant passages that answer the query",
    )

    # --- LLM Sampling & Reliability ---
    MAX_CONTEXT_LENGTH = _env_int("MAX_CONTEXT_LENGTH", 65536)
    MAX_OUTPUT_TOKENS = _env_int("MAX_OUTPUT_TOKENS", 4096)
    MAX_CONCURRENT_LLM_CALLS = _env_int("MAX_CONCURRENT_LLM_CALLS", 30)
    LLM_REQUEST_TIMEOUT = _env_float("LLM_REQUEST_TIMEOUT", 300.0)
    LLM_MAX_RETRIES = _env_int("LLM_MAX_RETRIES", 5)
    LLM_RETRY_DELAY = _env_float("LLM_RETRY_DELAY", 2.0)
    LLM_TEMPERATURE = _env_float("RAG_LLM_TEMPERATURE", 0.0)
    RETRY_COUNT = _env_int("RAG_RETRY_COUNT", 3)
    RETRY_DELAY = _env_float("RAG_RETRY_DELAY", 2.0)
    ENABLE_THINKING_KWARGS = _env_bool("RAG_ENABLE_THINKING_KWARGS", False)
    _LLM_SEED_RAW = _env_str("RAG_LLM_SEED", "")
    LLM_SEED = int(_LLM_SEED_RAW) if _LLM_SEED_RAW.lstrip("-").isdigit() else None

    # --- BiHypoRAG Scoring, HOP & Traversal ---
    RERANK_FREE_ALPHA = _env_float("RAG_RERANK_FREE_ALPHA", 0.35)
    BODY_INDEX_SEPARATE = _env_bool("RAG_BODY_INDEX_SEPARATE", True)
    HOP_TARGET = _env_str("RAG_HOP_TARGET", "q_minus_body").lower() or "q_minus_body"
    HOP_LINK_LIMIT = _env_int("RAG_HOP_LINK_LIMIT", 5)
    HOP_CANDIDATE_K = _env_int("RAG_HOP_CANDIDATE_K", 15)
    HOP_PAGE_SIZE = _env_int("RAG_HOP_PAGE_SIZE", 5000)
    HOP_GATHER_WAVE = _env_int("RAG_HOP_GATHER_WAVE", 1000)
    HOP_CONCURRENCY = _env_int("RAG_HOP_CONCURRENCY", 64)
    HOP_DECAY = _env_float("RAG_HOP_DECAY", 0.90)
    NEXT_EDGE_SCORE = _env_float("RAG_NEXT_EDGE_SCORE", 0.5)
    BIDIRECTIONAL_NEXT = _env_bool("RAG_BIDIRECTIONAL_NEXT", True)
    GRAPH_HOP_DEPTH = _env_int("RAG_GRAPH_HOP_DEPTH", 1)

    # --- Retrieval Channel Weights & Limits ---
    DEFAULT_TOP_K = _env_int("RAG_DEFAULT_TOP_K", 10)
    RRF_K_CONSTANT = _env_int("RAG_RRF_K", 60)
    RRF_VECTOR_WEIGHT = _env_float("RAG_RRF_VECTOR_WEIGHT", 1.3)
    RRF_TEXT_WEIGHT = _env_float("RAG_RRF_TEXT_WEIGHT", 1.0)
    VECTOR_SEARCH_LIMIT = _env_int("RAG_VECTOR_SEARCH_LIMIT", 20)
    TEXT_SEARCH_LIMIT = _env_int("RAG_TEXT_SEARCH_LIMIT", 20)
    GRAPH_SEARCH_LIMIT = _env_int("RAG_GRAPH_SEARCH_LIMIT", 10)
    GRAPH_FRONTIER_LIMIT = _env_int("RAG_GRAPH_FRONTIER_LIMIT", 6)
    GRAPH_SEED_RESERVE = _env_int("RAG_GRAPH_SEED_RESERVE", 2)
    CHANNEL_Q_MINUS_WEIGHT = _env_float("RAG_CHANNEL_Q_MINUS_WEIGHT", 0.45)
    CHANNEL_BODY_WEIGHT = _env_float("RAG_CHANNEL_BODY_WEIGHT", 0.45)
    CHANNEL_Q_PLUS_WEIGHT = _env_float("RAG_CHANNEL_Q_PLUS_WEIGHT", 0.10)
    ENABLE_QUERY_REWRITE = _env_bool("RAG_ENABLE_QUERY_REWRITE", False)
    QUERY_REWRITE_COUNT = _env_int("RAG_QUERY_REWRITE_COUNT", 2)
    QUERY_REWRITE_WEIGHT = _env_float("RAG_QUERY_REWRITE_WEIGHT", 0.85)
    ENABLE_BRIDGE_EXPANSION = _env_bool("RAG_ENABLE_BRIDGE_EXPANSION", True)
    BRIDGE_CONTEXT_TOP_K = _env_int("RAG_BRIDGE_CONTEXT_TOP_K", 5)
    BRIDGE_QUERY_COUNT = _env_int("RAG_BRIDGE_QUERY_COUNT", 2)
    BRIDGE_FOLLOWUP_WEIGHT = _env_float("RAG_BRIDGE_FOLLOWUP_WEIGHT", 0.85)
    BRIDGE_RRF_K = _env_int("RAG_BRIDGE_RRF_K", 20)
    BRIDGE_POOL_LIMIT = _env_int("RAG_BRIDGE_POOL_LIMIT", 25)
    BRIDGE_FOLLOWUP_LIMIT = _env_int("RAG_BRIDGE_FOLLOWUP_LIMIT", 15)
    NEXT_CONTEXT_WINDOW = _env_int("RAG_NEXT_CONTEXT_WINDOW", 1)

    # --- Chunking & Indexing ---
    MAX_CHUNK_SENTENCES = _env_int("RAG_MAX_CHUNK_SENTENCES", 8)
    MAX_PARALLEL_FILES = _env_int("RAG_MAX_PARALLEL_FILES", 24)
    PROGRESS_LOG_STEP = _env_int("RAG_PROGRESS_LOG_STEP", 1)
    CHUNK_CACHE_ENABLED = _env_bool("RAG_CHUNK_CACHE", True)
    CHUNK_CACHE_DIR = _env_str("RAG_CHUNK_CACHE_DIR", os.path.join("data", "index_cache"))

    # --- Ablation Toggles (Paper Table Correspondences) ---
    ABLATION_Q_MINUS = _env_bool("RAG_ABLATION_Q_MINUS", True)
    ABLATION_Q_PLUS = _env_bool("RAG_ABLATION_Q_PLUS", True)
    HYPO_CHANNEL_VARIANT = _env_str("RAG_HYPO_CHANNEL_VARIANT", "full").lower() or "full"
    USE_HOP_EDGES = _env_bool("RAG_USE_HOP_EDGES", True)
    USE_NEXT_EDGES = _env_bool("RAG_USE_NEXT_EDGES", True)
    USE_WEIGHTED_HOP = _env_bool("RAG_USE_WEIGHTED_HOP", True)

    # --- Benchmark Runner ---
    BENCHMARK_CONCURRENCY = _env_int("RAG_BENCHMARK_CONCURRENCY", 4)
    BENCHMARK_TIMESTAMP = _env_str("RAG_BENCHMARK_TIMESTAMP", "")
    BENCHMARK_SEEDS = _env_str("RAG_BENCHMARK_SEEDS", "")

    # --- Baseline Adapter Settings ---
    HOPRAG_DOC_WORKERS = _env_int("RAG_HOP_DOC_WORKERS", 4)
    HOPRAG_MAX_THREADS = _env_int("RAG_HOP_MAX_THREADS", 8)
    HOPRAG_NODE_BATCH = _env_int("RAG_HOP_NODE_BATCH", 200)
    HOPRAG_EDGE_BATCH = _env_int("RAG_HOP_EDGE_BATCH", 500)
    HOPRAG_EDGE_TOP_K = _env_int("RAG_HOP_EDGE_TOP_K", 30)
    HOPRAG_EDGE_CHUNK_SIZE = _env_int("RAG_HOP_EDGE_CHUNK_SIZE", 1000)
    HOPRAG_MAX_INPUT_CHARS = _env_int("RAG_HOP_MAX_INPUT_CHARS", 32000)
    HOPRAG_MAX_OUTPUT_TOKENS = _env_int("RAG_HOP_MAX_OUTPUT_TOKENS", 2048)
    HOPRAG_OUTPUT_ROOT = _env_str("RAG_HOP_OUTPUT_ROOT", "data/hoprag_output")

    MS_CONCURRENT_REQUESTS = _env_int("RAG_MS_CONCURRENT_REQUESTS", 48)
    MS_REPORT_MAX_TOKENS = _env_int("RAG_MS_REPORT_MAX_TOKENS", 4096)
    MS_OUTPUT_ROOT = _env_str("RAG_MS_OUTPUT_ROOT", "data/ms_graphrag_output")

    @classmethod
    def snapshot(cls) -> dict[str, Any]:
        """Return a secret-free dictionary of active experiment parameters."""
        return {
            "DEFAULT_MODEL": cls.DEFAULT_MODEL,
            "EMBEDDING_MODEL": cls.EMBEDDING_MODEL,
            "EMBEDDING_DIMENSIONS": cls.EMBEDDING_DIMENSIONS,
            "RERANK_FREE_ALPHA": cls.RERANK_FREE_ALPHA,
            "BODY_INDEX_SEPARATE": cls.BODY_INDEX_SEPARATE,
            "HOP_TARGET": cls.HOP_TARGET,
            "HOP_LINK_LIMIT": cls.HOP_LINK_LIMIT,
            "HOP_CANDIDATE_K": cls.HOP_CANDIDATE_K,
            "HOP_DECAY": cls.HOP_DECAY,
            "NEXT_EDGE_SCORE": cls.NEXT_EDGE_SCORE,
            "BIDIRECTIONAL_NEXT": cls.BIDIRECTIONAL_NEXT,
            "GRAPH_HOP_DEPTH": cls.GRAPH_HOP_DEPTH,
            "DEFAULT_TOP_K": cls.DEFAULT_TOP_K,
            "RRF_K_CONSTANT": cls.RRF_K_CONSTANT,
            "RRF_VECTOR_WEIGHT": cls.RRF_VECTOR_WEIGHT,
            "RRF_TEXT_WEIGHT": cls.RRF_TEXT_WEIGHT,
            "VECTOR_SEARCH_LIMIT": cls.VECTOR_SEARCH_LIMIT,
            "TEXT_SEARCH_LIMIT": cls.TEXT_SEARCH_LIMIT,
            "GRAPH_SEARCH_LIMIT": cls.GRAPH_SEARCH_LIMIT,
            "GRAPH_FRONTIER_LIMIT": cls.GRAPH_FRONTIER_LIMIT,
            "GRAPH_SEED_RESERVE": cls.GRAPH_SEED_RESERVE,
            "CHANNEL_Q_MINUS_WEIGHT": cls.CHANNEL_Q_MINUS_WEIGHT,
            "CHANNEL_BODY_WEIGHT": cls.CHANNEL_BODY_WEIGHT,
            "CHANNEL_Q_PLUS_WEIGHT": cls.CHANNEL_Q_PLUS_WEIGHT,
            "ENABLE_QUERY_REWRITE": cls.ENABLE_QUERY_REWRITE,
            "QUERY_REWRITE_COUNT": cls.QUERY_REWRITE_COUNT,
            "QUERY_REWRITE_WEIGHT": cls.QUERY_REWRITE_WEIGHT,
            "ENABLE_BRIDGE_EXPANSION": cls.ENABLE_BRIDGE_EXPANSION,
            "BRIDGE_CONTEXT_TOP_K": cls.BRIDGE_CONTEXT_TOP_K,
            "BRIDGE_QUERY_COUNT": cls.BRIDGE_QUERY_COUNT,
            "BRIDGE_FOLLOWUP_WEIGHT": cls.BRIDGE_FOLLOWUP_WEIGHT,
            "BRIDGE_RRF_K": cls.BRIDGE_RRF_K,
            "BRIDGE_POOL_LIMIT": cls.BRIDGE_POOL_LIMIT,
            "BRIDGE_FOLLOWUP_LIMIT": cls.BRIDGE_FOLLOWUP_LIMIT,
            "NEXT_CONTEXT_WINDOW": cls.NEXT_CONTEXT_WINDOW,
            "MAX_CHUNK_SENTENCES": cls.MAX_CHUNK_SENTENCES,
            "ABLATION_Q_MINUS": cls.ABLATION_Q_MINUS,
            "ABLATION_Q_PLUS": cls.ABLATION_Q_PLUS,
            "HYPO_CHANNEL_VARIANT": cls.HYPO_CHANNEL_VARIANT,
            "USE_HOP_EDGES": cls.USE_HOP_EDGES,
            "USE_NEXT_EDGES": cls.USE_NEXT_EDGES,
            "USE_WEIGHTED_HOP": cls.USE_WEIGHTED_HOP,
            "LLM_TEMPERATURE": cls.LLM_TEMPERATURE,
            "LLM_SEED": cls.LLM_SEED,
        }
