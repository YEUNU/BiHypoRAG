"""MS GraphRAG indexing wired to configured OpenAI-compatible generation and embedding endpoints."""
from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from core.config import RAGConfig

logger = logging.getLogger("BiHypoRAG")

_OUTPUT_ROOT = Path(RAGConfig.MS_OUTPUT_ROOT)


def output_dir_for(corpus_tag: str) -> Path:
    return (_OUTPUT_ROOT / corpus_tag).resolve()


def cache_dir_for(corpus_tag: str) -> Path:
    return (_OUTPUT_ROOT / corpus_tag / "_cache").resolve()


def input_dir_for(corpus_tag: str) -> Path:
    return (_OUTPUT_ROOT / corpus_tag / "_input").resolve()


def _stage_input_files(dataset_path: str, corpus_tag: str) -> Path:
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

    logger.info("MS staging: %d files materialized at %s", len(files), staged)
    return staged


def _register_local_models_with_litellm() -> None:
    import litellm

    gen_model = RAGConfig.DEFAULT_MODEL
    embed_model = RAGConfig.EMBEDDING_MODEL
    embed_dim = RAGConfig.EMBEDDING_DIMENSIONS
    base_meta = {
        "max_tokens": 16384,
        "max_input_tokens": 16384,
        "max_output_tokens": 4096,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "litellm_provider": "openai",
        "supports_response_schema": True,
    }
    litellm.register_model({
        f"openai/{gen_model}": {**base_meta, "mode": "chat"},
        f"openai/{embed_model}": {**base_meta, "mode": "embedding", "max_input_tokens": 32768, "output_vector_size": embed_dim},
    })


def build_config(corpus_tag: str, staged_input_dir: Path):
    """Construct a GraphRagConfig pointing LiteLLM at configured generation and embedding endpoints."""
    _register_local_models_with_litellm()

    from graphrag.config.models.graph_rag_config import GraphRagConfig
    from graphrag_cache import CacheConfig
    from graphrag_input import InputConfig
    from graphrag_llm.config.model_config import ModelConfig
    from graphrag_storage import StorageConfig, StorageType
    from graphrag_vectors import IndexSchema, VectorStoreConfig

    out_dir = output_dir_for(corpus_tag)
    cache_dir = cache_dir_for(corpus_tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    gen_url = RAGConfig.VLLM_URL
    gen_key = RAGConfig.VLLM_API_KEY
    gen_model = RAGConfig.DEFAULT_MODEL
    embed_url = RAGConfig.VLLM_EMBED_URL
    embed_key = RAGConfig.VLLM_EMBED_API_KEY
    embed_model = RAGConfig.EMBEDDING_MODEL
    embed_dim = RAGConfig.EMBEDDING_DIMENSIONS

    cfg = GraphRagConfig(
        completion_models={
            "default_completion_model": ModelConfig(
                type="litellm",
                model_provider="openai",
                model=gen_model,
                api_base=gen_url,
                api_key=gen_key,
                call_args={"temperature": 0.0, "max_tokens": 1500},
            ),
            "report_completion_model": ModelConfig(
                type="litellm",
                model_provider="openai",
                model=gen_model,
                api_base=gen_url,
                api_key=gen_key,
                call_args={"temperature": 0.0, "max_tokens": RAGConfig.MS_REPORT_MAX_TOKENS},
            ),
        },
        embedding_models={
            "default_embedding_model": ModelConfig(
                type="litellm",
                model_provider="openai",
                model=embed_model,
                api_base=embed_url,
                api_key=embed_key,
                call_args={"encoding_format": "float"},
            ),
        },
        input=InputConfig(file_pattern=r".*\.txt$"),
        input_storage=StorageConfig(type=StorageType.File, base_dir=str(staged_input_dir)),
        output_storage=StorageConfig(type=StorageType.File, base_dir=str(out_dir)),
        cache=CacheConfig(storage=StorageConfig(type=StorageType.File, base_dir=str(cache_dir))),
        vector_store=VectorStoreConfig(
            db_uri=str(out_dir / "lancedb"),
            index_schema={
                name: IndexSchema(index_name=name, vector_size=embed_dim)
                for name in ("entity_description", "community_full_content", "text_unit_text")
            },
        ),
    )
    cfg.community_reports.completion_model_id = "report_completion_model"
    cfg.concurrent_requests = RAGConfig.MS_CONCURRENT_REQUESTS
    return cfg


async def run_official_index(dataset_path: str, corpus_tag: str) -> None:
    """Stage inputs, build config, and run the MS GraphRAG indexing pipeline."""
    from graphrag.api.index import build_index
    from graphrag.config.enums import IndexingMethod

    staged_input = _stage_input_files(dataset_path, corpus_tag)
    config = build_config(corpus_tag, staged_input)
    out_dir = output_dir_for(corpus_tag)

    logger.info(
        "MS indexing: corpus_tag=%s, %d input files, output=%s, gen=%s embed=%s",
        corpus_tag, len(list(staged_input.iterdir())), out_dir,
        RAGConfig.VLLM_URL, RAGConfig.VLLM_EMBED_URL,
    )

    results = await build_index(config=config, method=IndexingMethod.Standard, verbose=False)
    failures = [r for r in results if getattr(r, "errors", None)]
    if failures:
        detail = "; ".join(f"{getattr(r, 'workflow', '?')}: {r.errors}" for r in failures)
        raise RuntimeError(f"MS GraphRAG indexing failed: {detail}")

    expected = [
        "entities.parquet",
        "relationships.parquet",
        "communities.parquet",
        "community_reports.parquet",
        "text_units.parquet",
        "documents.parquet",
    ]
    missing = [name for name in expected if not (out_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"MS GraphRAG indexing missing output files in {out_dir}: {missing}")
    logger.info("MS indexing produced all expected parquet files at %s", out_dir)
