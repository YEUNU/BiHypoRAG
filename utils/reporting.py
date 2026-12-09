"""Benchmark report artifact writer (.summary.json, .details.jsonl, .traces.jsonl, .failures_topk.jsonl)."""
import json
from pathlib import Path
from typing import Any


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _collect_trace_steps(trace: Any) -> list[str]:
    if not isinstance(trace, list):
        return []
    return [str(item.get("step", "")).strip() for item in trace if isinstance(item, dict) and str(item.get("step", "")).strip()]


def _build_failure_records(details: list[dict[str, Any]], top_k: int = 30) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for idx, item in enumerate(details, start=1):
        has_error = bool(item.get("error"))
        f1_val = float(item.get("f1", 0.0) or 0.0)
        em_val = float(item.get("exact_match", 0.0) or 0.0)
        if not has_error and em_val >= 1.0:
            continue
        failures.append({
            "rank_hint": idx,
            "query": item.get("query", ""),
            "question_type": item.get("question_type", ""),
            "exact_match": em_val,
            "f1": f1_val,
            "contains_match": float(item.get("contains_match", 0.0) or 0.0),
            "rouge_l": float(item.get("rouge_l", 0.0) or 0.0),
            "sp_f1": float(item.get("sp_f1", 0.0) or 0.0),
            "recall@10": float(item.get("recall@10", 0.0) or 0.0),
            "mrr@10": float(item.get("mrr@10", 0.0) or 0.0),
            "latency": float(item.get("latency", 0.0) or 0.0),
            "answer": item.get("answer", ""),
            "ground_truth": item.get("ground_truth", ""),
            "error": item.get("error", ""),
            "trace_steps": _collect_trace_steps(item.get("interaction_trace", [])),
        })
    failures.sort(key=lambda item: (item["f1"], item["exact_match"], -item["sp_f1"], -item["latency"]))
    return failures[: max(1, top_k)]


def write_report_artifacts(summary: dict[str, Any], result_file: Path) -> None:
    """Write sidecar summary, per-query details, traces, and worst-case failures."""
    details = summary.get("details", [])
    if not isinstance(details, list):
        details = []

    stem = result_file.stem
    overview = {key: value for key, value in summary.items() if key != "details"}
    _write_json(result_file.with_name(f"{stem}.summary.json"), overview)

    detail_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(details, start=1):
        trace = item.get("interaction_trace", [])
        detail_rows.append({
            "idx": idx,
            "id": item.get("id", ""),
            "query": item.get("query", ""),
            "question_type": item.get("question_type", ""),
            "answer": item.get("answer", ""),
            "ground_truth": item.get("ground_truth", ""),
            "exact_match": float(item.get("exact_match", 0.0) or 0.0),
            "f1": float(item.get("f1", 0.0) or 0.0),
            "contains_match": float(item.get("contains_match", 0.0) or 0.0),
            "rouge_l": float(item.get("rouge_l", 0.0) or 0.0),
            "sp_f1": float(item.get("sp_f1", 0.0) or 0.0),
            "recall@2": float(item.get("recall@2", 0.0) or 0.0),
            "recall@5": float(item.get("recall@5", 0.0) or 0.0),
            "recall@10": float(item.get("recall@10", 0.0) or 0.0),
            "mrr@10": float(item.get("mrr@10", 0.0) or 0.0),
            "ndcg@10": float(item.get("ndcg@10", 0.0) or 0.0),
            "abstained": float(item.get("abstained", 0.0) or 0.0),
            "latency": float(item.get("latency", 0.0) or 0.0),
            "error": item.get("error", ""),
            "trace_steps": _collect_trace_steps(trace),
        })
        trace_rows.append({
            "idx": idx,
            "query": item.get("query", ""),
            "interaction_trace": trace,
        })

    _write_jsonl(result_file.with_name(f"{stem}.details.jsonl"), detail_rows)
    _write_jsonl(result_file.with_name(f"{stem}.traces.jsonl"), trace_rows)
    _write_jsonl(result_file.with_name(f"{stem}.failures_topk.jsonl"), _build_failure_records(details))
