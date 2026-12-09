"""Unified indexing CLI runner (pure text corpus, raises immediately on error)."""
import asyncio
import logging
import os
from typing import Optional

from core.config import RAGConfig
from models.bihypo.graphrag import GraphRAG
from models.naive.naive_rag import NaiveRAG


logger = logging.getLogger("BiHypoRAG")


async def run_indexing(
    dataset_path: str,
    strategy: str,
    model_id: str,
    corpus_tag: Optional[str] = None,
) -> None:
    tag = corpus_tag or "default"
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")

    if strategy == "ms_graphrag":
        from models.ms_graphrag.official_indexer import run_official_index as run_ms_index
        await run_ms_index(dataset_path=dataset_path, corpus_tag=tag)
        return

    if strategy == "hoprag":
        from models.hoprag.official_indexer import run_official_index as run_hop_index
        await run_hop_index(dataset_path=dataset_path, corpus_tag=tag)
        return

    if strategy == "bihypo":
        engine = GraphRAG(strategy=strategy, indexing_model_id=model_id, corpus_tag=tag)
        is_graph = True
    elif strategy == "naive":
        engine = NaiveRAG(strategy=strategy, corpus_tag=tag)
        is_graph = False
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    all_files = sorted(f for f in os.listdir(dataset_path) if f.endswith((".txt", ".md")))
    if not all_files:
        raise ValueError(f"No .txt or .md files found in {dataset_path}")

    already_indexed = await engine.list_indexed_filenames()
    files = [fn for fn in all_files if fn not in already_indexed]
    if already_indexed:
        logger.info(
            "Resuming indexing (%s/%s): %d already indexed, %d remaining",
            strategy, tag, len(already_indexed), len(files),
        )

    sem = asyncio.Semaphore(max(1, RAGConfig.MAX_PARALLEL_FILES))
    done_count = 0
    lock = asyncio.Lock()

    async def _process_one(filename: str) -> Optional[str]:
        nonlocal done_count
        async with sem:
            path = os.path.join(dataset_path, filename)
            with open(path, "r", encoding="utf-8") as fh:
                content = fh.read()
            doc_id = await engine.index_document(filename, content)
            async with lock:
                done_count += 1
                if done_count % max(1, RAGConfig.PROGRESS_LOG_STEP) == 0 or done_count == len(files):
                    logger.info("Indexed %d/%d: %s", done_count, len(files), filename)
            return doc_id if is_graph else None

    if files:
        await asyncio.gather(*[_process_one(fn) for fn in files])

    if is_graph:
        await engine.flush_graph_batch()
        await engine.build_all_hop_edges()

    logger.info("Indexing complete: strategy=%s corpus_tag=%s files=%d", strategy, tag, len(all_files))
