#!/usr/bin/env python3
"""Post-hoc K-partition stability analysis (ID-aligned, Student's t 95% CI)."""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import json
import math
import random
from pathlib import Path
from typing import Any, Optional


def _student_t_integral(x: float, df: int, steps: int = 400) -> float:
    """Integrate Student's t PDF from 0 to x >= 0 via composite Simpson's rule."""
    if x <= 0.0:
        return 0.0
    if steps % 2 == 1:
        steps += 1
    coef = math.exp(math.lgamma((df + 1) / 2.0) - math.lgamma(df / 2.0)) / math.sqrt(df * math.pi)
    power = -(df + 1) / 2.0
    h = x / steps

    def pdf(t: float) -> float:
        return coef * ((1.0 + (t * t) / df) ** power)

    total = pdf(0.0) + pdf(x)
    for i in range(1, steps):
        total += (4.0 if i % 2 == 1 else 2.0) * pdf(i * h)
    return total * h / 3.0


@lru_cache(maxsize=64)
def _t_critical_95(df: int) -> float:
    """Compute exact two-sided 95% Student's t critical value t_{0.975, df}."""
    if df < 1:
        return 0.0
    target = 0.475
    lo, hi = 0.0, 2.0
    while _student_t_integral(hi, df) < target:
        lo = hi
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _student_t_integral(mid, df) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _agg(values: list[float]) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "t_crit": 0.0, "k": 0}
    mean = sum(values) / n
    if n == 1:
        return {"mean": mean, "std": 0.0, "ci95_low": mean, "ci95_high": mean, "t_crit": 0.0, "k": 1}
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
    crit = _t_critical_95(n - 1)
    margin = crit * std / math.sqrt(n)
    return {
        "mean": mean,
        "std": std,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
        "t_crit": crit,
        "k": n,
    }


def _numeric_metric_keys(rows: list[dict[str, Any]]) -> list[str]:
    keys: set[str] = set()
    for r in rows:
        for k, v in r.items():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)) and not k.startswith("_"):
                keys.add(k)
    return sorted(keys)


def _fold_indices(n: int, k: int, seed: int) -> list[list[int]]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    folds, base, rem = [], n // k, n % k
    start = 0
    for i in range(k):
        size = base + (1 if i < rem else 0)
        folds.append(idx[start : start + size])
        start += size
    return [f for f in folds if f]


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: (str(r.get("id") or ""), str(r.get("query") or "")))


def _fold_stats(rows: list[dict[str, Any]], k: int, seed: int) -> dict[str, Any]:
    sorted_rows = _sort_rows(rows)
    metrics = _numeric_metric_keys(sorted_rows)
    folds = _fold_indices(len(sorted_rows), k, seed)
    out: dict[str, Any] = {}
    for m in metrics:
        fold_means = [
            _mean([
                float(sorted_rows[i][m])
                for i in f
                if isinstance(sorted_rows[i].get(m), (int, float)) and not isinstance(sorted_rows[i].get(m), bool)
            ])
            for f in folds
        ]
        out[m] = {**_agg(fold_means), "fold_means": fold_means}
    return out


def _analyze_strategy(summary: dict[str, Any], k: int, seed: int) -> dict[str, Any]:
    rows = [r for r in (summary.get("details") or []) if isinstance(r, dict)]
    result: dict[str, Any] = {
        "n_queries": len(rows),
        "overall": _fold_stats(rows, k, seed),
        "by_type": {},
    }
    types: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        types.setdefault(str(r.get("question_type", "default")), []).append(r)
    for qtype, qrows in sorted(types.items()):
        if len(qrows) >= k:
            result["by_type"][qtype] = {"n": len(qrows), "metrics": _fold_stats(qrows, k, seed)}
    return result


def _load_result_files(run_dir: Optional[Path], explicit: list[str]) -> dict[str, dict[str, Any]]:
    paths: list[Path] = [Path(p) for p in explicit]
    if run_dir:
        for p in sorted(run_dir.rglob("*.json")):
            if p.name.endswith((".summary.json", ".stage_diagnostics.json")):
                continue
            paths.append(p)
    out: dict[str, dict[str, Any]] = {}
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("details"), list) and data.get("strategy"):
            out[str(data["strategy"])] = data
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-hoc K-partition stability analysis (ID-aligned, Student's t 95% CI).")
    ap.add_argument("--run-dir", type=str, default=None, help="data/results/<timestamp> dir to scan")
    ap.add_argument("--results", nargs="*", default=[], help="explicit result JSON files")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else None
    summaries = _load_result_files(run_dir, args.results)
    if not summaries:
        raise SystemExit("No strategy result JSONs found (need a `details` list + `strategy`).")

    agg = {strat: _analyze_strategy(s, args.k, args.seed) for strat, s in sorted(summaries.items())}
    meta = {"k": args.k, "seed": args.seed, "strategies": sorted(summaries.keys())}

    out_dir = Path(args.out_dir) if args.out_dir else (run_dir or Path("."))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "kfold_aggregate.json").write_text(
        json.dumps({"meta": meta, "strategies": agg}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with open(out_dir / "kfold_figure.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["strategy", "scope", "metric", "mean", "std", "ci95_low", "ci95_high", "k"])
        for strat, sa in agg.items():
            for metric, st in sa["overall"].items():
                w.writerow([strat, "overall", metric, f"{st['mean']:.6f}", f"{st['std']:.6f}",
                            f"{st['ci95_low']:.6f}", f"{st['ci95_high']:.6f}", st["k"]])
            for qtype, td in sa["by_type"].items():
                for metric, st in td["metrics"].items():
                    w.writerow([strat, f"type:{qtype}", metric, f"{st['mean']:.6f}", f"{st['std']:.6f}",
                                f"{st['ci95_low']:.6f}", f"{st['ci95_high']:.6f}", st["k"]])

    print(f"\n{args.k}-partition ID-aligned stability (seed={args.seed}, Student's t 95% CI) over {meta['strategies']}\n")
    headline = ["exact_match", "f1", "rouge_l", "sp_f1", "recall@10", "mrr@10", "ndcg@10", "latency"]
    for strat, sa in agg.items():
        print(f"[{strat}] n={sa['n_queries']}")
        for m in headline:
            if m in sa["overall"]:
                st = sa["overall"][m]
                print(f"  {m:16s} {st['mean']:.4f} ± {st['std']:.4f}  (95% CI {st['ci95_low']:.4f}..{st['ci95_high']:.4f})")
    print(f"\nWrote {out_dir / 'kfold_aggregate.json'} and {out_dir / 'kfold_figure.csv'}")


if __name__ == "__main__":
    main()
