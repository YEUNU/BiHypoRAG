"""Unified benchmark runner using deterministic standard RAG metrics (raises immediately on error)."""
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

from core.config import RAGConfig
from models.bihypo.graphrag import GraphRAG
from models.naive.naive_rag import NaiveRAG
from utils.metrics import evaluate_qa_response
from utils.reporting import write_report_artifacts


logger = logging.getLogger("BiHypoRAG")


def _build_engine(strategy: str, model_id: str, corpus_tag: str):
    if strategy == "bihypo":
        return GraphRAG(strategy=strategy, corpus_tag=corpus_tag)
    if strategy == "naive":
        return NaiveRAG(strategy=strategy, corpus_tag=corpus_tag)
    if strategy == "hoprag":
        from models.hoprag.hoprag_adapter import HopRAGAdapter
        return HopRAGAdapter(model_id=model_id, corpus_tag=corpus_tag)
    if strategy == "ms_graphrag":
        from models.ms_graphrag.ms_adapter import MSGraphRAGAdapter
        return MSGraphRAGAdapter(model_id=model_id, corpus_tag=corpus_tag)
    raise ValueError(f"Unknown strategy: {strategy}")


def _recompute_aggregates(summary: dict[str, Any]) -> None:
    rows = summary.get("details") or []
    ref = rows[-1] if rows else {}
    numeric_keys = [k for k, v in ref.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]

    def _avg(subset: list[dict[str, Any]], key: str) -> float:
        vals = [r[key] for r in subset if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]
        return sum(vals) / len(vals) if vals else 0.0

    for key in numeric_keys:
        summary[f"avg_{key}"] = _avg(rows, key)

    by_type: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_type.setdefault(str(row.get("question_type") or "default"), []).append(row)
    summary["type_summaries"] = {
        qtype: {"count": len(items), **{f"avg_{k}": _avg(items, k) for k in numeric_keys}}
        for qtype, items in by_type.items()
    }


async def run_benchmark(
    queries_file: str,
    strategy: str,
    model_id: str,
    corpus_tag: str = "default",
    output_dir: Optional[Path] = None,
    limit: Optional[int] = None,
    seed: Optional[int] = None,
) -> dict[str, Any]:
    if seed is not None:
        RAGConfig.LLM_SEED = int(seed)

    qpath = Path(queries_file)
    if not qpath.exists():
        raise FileNotFoundError(f"Queries file not found: {queries_file}")

    benchmark_data = json.loads(qpath.read_text(encoding="utf-8"))
    if limit is not None:
        benchmark_data = benchmark_data[: max(0, int(limit))]
    if not benchmark_data:
        raise ValueError(f"No queries loaded from {queries_file}")

    engine = _build_engine(strategy, model_id, corpus_tag)
    dataset_name = str(benchmark_data[0].get("dataset") or "benchmark")

    timestamp = RAGConfig.BENCHMARK_TIMESTAMP or time.strftime("%Y%m%d_%H%M%S")
    base_dir = output_dir or (Path("data/results") / timestamp)
    run_dir = base_dir / strategy / corpus_tag
    if seed is not None:
        run_dir = run_dir / f"seed_{int(seed)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    result_file = run_dir / f"{strategy}_{corpus_tag}.json"
    checkpoint_file = run_dir / f"{strategy}_{corpus_tag}.checkpoint.jsonl"

    def _item_key(item: dict[str, Any]) -> str:
        item_id = str(item.get("id") or "").strip()
        return item_id if item_id else str(item["query"])

    completed_by_key: dict[str, dict[str, Any]] = {}
    if checkpoint_file.exists():
        for raw_line in checkpoint_file.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            rec = json.loads(raw_line)
            if isinstance(rec, dict):
                completed_by_key[_item_key(rec)] = rec

    pending_items = [item for item in benchmark_data if _item_key(item) not in completed_by_key]
    if completed_by_key:
        logger.info(
            "[%s] Resuming from checkpoint: %d completed, %d remaining",
            strategy, len(completed_by_key), len(pending_items),
        )

    sem = asyncio.Semaphore(max(1, RAGConfig.BENCHMARK_CONCURRENCY))
    lock = asyncio.Lock()
    done_count = len(benchmark_data) - len(pending_items)
    total = len(benchmark_data)

    async def _eval_one(item: dict[str, Any]) -> None:
        nonlocal done_count
        async with sem:
            query = str(item["query"])
            ground_truth = str(item.get("ground_truth", ""))
            supp_docs = list(item.get("supporting_docs") or [])
            supp_facts = list(item.get("supporting_facts") or [])
            qtype = str(item.get("question_type") or "default")

            started = time.time()
            response, retrieved_sources, trace = await engine.run_workflow(query, [])
            latency = time.time() - started

            metrics = evaluate_qa_response(
                response=response,
                ground_truth=ground_truth,
                retrieved_sources=retrieved_sources,
                supporting_docs=supp_docs,
                supporting_facts=supp_facts,
                answer_aliases=list(item.get("answer_aliases") or []),
            )
            row = {
                "id": item.get("id", ""),
                "query": query,
                "question_type": qtype,
                "answer": response,
                "ground_truth": ground_truth,
                "supporting_docs": supp_docs,
                "retrieved_sources": retrieved_sources,
                "interaction_trace": trace,
                "latency": latency,
                **metrics,
            }
            async with lock:
                completed_by_key[_item_key(row)] = row
                with open(checkpoint_file, "a", encoding="utf-8") as ck_fh:
                    ck_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    ck_fh.flush()
                done_count += 1
                logger.info(
                    "[%s] (%d/%d) [%s] EM=%.0f F1=%.2f SP-F1=%.2f R@10=%.2f Lat=%.2fs",
                    strategy, done_count, total, qtype,
                    metrics["exact_match"], metrics["f1"], metrics["sp_f1"], metrics["recall@10"], latency,
                )

    if pending_items:
        await asyncio.gather(*[_eval_one(item) for item in pending_items])

    results = [completed_by_key[_item_key(item)] for item in benchmark_data]

    summary: dict[str, Any] = {
        "strategy": strategy,
        "corpus_tag": corpus_tag,
        "dataset": dataset_name,
        "queries_count": len(results),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "models": {"default": RAGConfig.DEFAULT_MODEL, "embedding": RAGConfig.EMBEDDING_MODEL},
        "config": RAGConfig.snapshot(),
        "details": results,
    }
    _recompute_aggregates(summary)
    write_report_artifacts(summary, result_file)

    slim = {
        **summary,
        "details": [{k: v for k, v in d.items() if k != "interaction_trace"} for d in results],
    }
    result_file.write_text(json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


async def run_benchmark_multi_seed(
    queries_file: str,
    strategy: str,
    model_id: str,
    corpus_tag: str = "default",
    output_dir: Optional[Path] = None,
    limit: Optional[int] = None,
) -> None:
    raw_seeds = RAGConfig.BENCHMARK_SEEDS
    seeds = [int(s.strip()) for s in raw_seeds.split(",") if s.strip().lstrip("-").isdigit()] if raw_seeds else []
    if not seeds:
        await run_benchmark(queries_file, strategy, model_id, corpus_tag=corpus_tag, output_dir=output_dir, limit=limit)
        return
    for seed in seeds:
        await run_benchmark(queries_file, strategy, model_id, corpus_tag=corpus_tag, output_dir=output_dir, limit=limit, seed=seed)
