"""BiHypoRAG CLI entry point."""
import argparse
import asyncio
import logging
import os
import sys
import time
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from cli.benchmark import run_benchmark_multi_seed
from cli.index import run_indexing
from core.config import RAGConfig
from core.neo4j_service import Neo4jService
from core.vllm_client import VLLMClient


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("BiHypoRAG")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BiHypoRAG Indexing & Benchmark CLI")
    parser.add_argument("--mode", choices=["index", "benchmark", "benchmark_all"], required=True)
    parser.add_argument("--strategy", choices=["bihypo", "naive", "hoprag", "ms_graphrag"], default="bihypo")
    parser.add_argument("--model", default="local")
    parser.add_argument("--dataset", default="data/musique/corpus")
    parser.add_argument("--queries-file", "--queries_file", dest="queries_file", default="data/musique/queries.json")
    parser.add_argument("--corpus-tag", default="default")
    parser.add_argument("--output-dir", default=None, help="Output directory (enables automatic checkpoint resume).")
    parser.add_argument("--clear-graph", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser


async def main() -> None:
    args = _build_parser().parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else None
    try:
        if args.mode == "index":
            if args.clear_graph:
                neo4j = Neo4jService()
                logger.warning("Clearing Neo4j graph before indexing...")
                await neo4j.execute_query("MATCH (n) DETACH DELETE n")
            await run_indexing(args.dataset, args.strategy, args.model, corpus_tag=args.corpus_tag)
        elif args.mode == "benchmark":
            await run_benchmark_multi_seed(
                args.queries_file,
                args.strategy,
                args.model,
                corpus_tag=args.corpus_tag,
                output_dir=out_dir,
                limit=args.limit,
            )
        elif args.mode == "benchmark_all":
            ts = RAGConfig.BENCHMARK_TIMESTAMP or time.strftime("%Y%m%d_%H%M%S")
            target_dir = out_dir or (Path("data/results") / ts)
            target_dir.mkdir(parents=True, exist_ok=True)
            for strategy in ("naive", "bihypo", "hoprag", "ms_graphrag"):
                await run_benchmark_multi_seed(
                    args.queries_file,
                    strategy,
                    args.model,
                    corpus_tag=args.corpus_tag,
                    output_dir=target_dir,
                    limit=args.limit,
                )
    finally:
        await Neo4jService.global_close()
        await VLLMClient.global_close()


if __name__ == "__main__":
    asyncio.run(main())
