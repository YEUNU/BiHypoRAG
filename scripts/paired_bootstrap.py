"""Query-level paired bootstrap statistical comparison (BiHypoRAG vs baselines)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_METRICS = [
    "exact_match",
    "f1",
    "contains_match",
    "rouge_l",
    "sp_f1",
    "recall@2",
    "recall@5",
    "recall@10",
    "mrr@10",
    "map@10",
    "ndcg@10",
    "fact_recall@10",
]
N_BOOT = 10000
SEED = 42


def _load(path: str) -> tuple[str, dict[str, dict[str, Any]]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    strat = str(data["strategy"])
    by_key = {
        str(r.get("id") or r["query"]): r
        for r in (data.get("details") or [])
        if isinstance(r, dict)
    }
    return strat, by_key


def _paired_diffs(target: dict[str, dict[str, Any]], base: dict[str, dict[str, Any]], metric: str) -> np.ndarray:
    diffs: list[float] = []
    for key, tr in target.items():
        br = base.get(key)
        if br is None:
            continue
        tv, bv = tr.get(metric), br.get(metric)
        if isinstance(tv, (int, float)) and isinstance(bv, (int, float)):
            diffs.append(float(tv) - float(bv))
    return np.asarray(diffs, dtype=float)


def _bootstrap(diffs: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    n = len(diffs)
    if n == 0:
        return {"n": 0}
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    n_le = int(np.sum(boot_means <= 0.0))
    n_ge = int(np.sum(boot_means >= 0.0))
    p_value = float(min(1.0, 2.0 * (min(n_le, n_ge) + 1) / (N_BOOT + 1)))
    return {
        "n": n,
        "mean_diff": float(diffs.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_value": p_value,
        "significant": bool(lo > 0 or hi < 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired bootstrap CI comparison of BiHypoRAG vs baselines.")
    ap.add_argument("--bihypo", required=True, help="Path to BiHypoRAG result JSON.")
    ap.add_argument("--baselines", nargs="+", required=True, help="Paths to baseline result JSONs.")
    ap.add_argument("--out-dir", required=True, help="Directory for output JSON/CSV.")
    ap.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS)
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    _, bihypo = _load(args.bihypo)
    baselines = dict(_load(p) for p in args.baselines)

    results: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in args.metrics}
    for m in args.metrics:
        for strat, base in baselines.items():
            results[m][strat] = _bootstrap(_paired_diffs(bihypo, base, m), rng)
        n_comparisons = sum(1 for st in results[m].values() if st.get("n", 0) > 0)
        for st in results[m].values():
            if st.get("n", 0) > 0:
                p_bonf = float(min(1.0, st["p_value"] * max(1, n_comparisons)))
                st["n_comparisons"] = n_comparisons
                st["p_bonferroni"] = p_bonf
                st["significant_bonferroni"] = bool(p_bonf < 0.05)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_bootstrap.json").write_text(
        json.dumps({"n_boot": N_BOOT, "seed": SEED, "results": results}, indent=2),
        encoding="utf-8",
    )
    with (out_dir / "paired_bootstrap.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "metric",
            "baseline",
            "n",
            "mean_diff",
            "ci95_low",
            "ci95_high",
            "p_value",
            "p_bonferroni",
            "significant",
            "significant_bonferroni",
        ])
        for m in args.metrics:
            for strat, st in results[m].items():
                if st.get("n", 0):
                    w.writerow([
                        m,
                        strat,
                        st["n"],
                        f"{st['mean_diff']:.4f}",
                        f"{st['ci95_low']:.4f}",
                        f"{st['ci95_high']:.4f}",
                        f"{st['p_value']:.6g}",
                        f"{st['p_bonferroni']:.6g}",
                        st["significant"],
                        st["significant_bonferroni"],
                    ])

    print(f"BiHypoRAG vs baselines — paired bootstrap (N={N_BOOT}, seed={SEED})")
    for m in args.metrics:
        print(f"\n{m}:")
        for strat, st in results[m].items():
            if not st.get("n"):
                continue
            sig = "**" if st["significant_bonferroni"] else ("* " if st["significant"] else "  ")
            print(
                f"  vs {strat:12s} delta={st['mean_diff']:+.4f}  [{st['ci95_low']:+.4f}, {st['ci95_high']:+.4f}]"
                f"  p={st['p_value']:.4g}  p_bonf={st['p_bonferroni']:.4g} {sig} (n={st['n']})"
            )


if __name__ == "__main__":
    main()
