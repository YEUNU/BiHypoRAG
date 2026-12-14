#!/usr/bin/env python3
"""Deep-dive error/hop breakdown for 3x4 results and paired ablation summaries."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.paired_bootstrap import N_BOOT, SEED, _bootstrap, _load, _paired_diffs


DATASETS = ("musique", "2wikimultihopqa", "hotpotqa")
MODELS = ("bihypo", "hoprag", "ms_graphrag", "naive")
ABLATION_METRICS = (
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
    "doc_match",
    "latency",
)
COMPARE_METRICS = ("exact_match", "f1", "contains_match", "sp_f1", "recall@10", "fact_recall@10", "latency")


def _mean_metrics(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {"count": len(rows)}
    for k in keys:
        vals = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
        out[k] = (sum(vals) / len(vals)) if vals else 0.0
    return out


def compute_deep_dive(exp_dir: Path) -> dict[str, Any]:
    """Analyze hop-count breakdown, question-type breakdown, and retrieval-vs-reasoning bottlenecks."""
    musique_hops: dict[str, dict[str, Any]] = {}
    qtype_breakdown: dict[str, dict[str, Any]] = {}
    bottleneck: dict[str, dict[str, Any]] = {}

    summary_keys = ("exact_match", "f1", "contains_match", "sp_f1", "recall@10", "fact_recall@10", "latency")
    for ds in DATASETS:
        qtype_breakdown[ds] = {}
        bottleneck[ds] = {}
        for m in MODELS:
            res_path = exp_dir / ds / m / ds / f"{m}_{ds}.json"
            if not res_path.exists():
                raise FileNotFoundError(f"Missing expected result JSON: {res_path}")
            rows: list[dict[str, Any]] = json.loads(res_path.read_text(encoding="utf-8")).get("details") or []
            if not rows:
                raise ValueError(f"Empty details in {res_path}")

            by_qtype: dict[str, list[dict[str, Any]]] = {}
            full_recall_rows: list[dict[str, Any]] = []
            partial_recall_rows: list[dict[str, Any]] = []
            for r in rows:
                qt = str(r.get("question_type") or "default")
                by_qtype.setdefault(qt, []).append(r)
                if float(r.get("recall@10", 0.0)) >= 1.0 - 1e-9:
                    full_recall_rows.append(r)
                else:
                    partial_recall_rows.append(r)

            qtype_breakdown[ds][m] = {
                qt: _mean_metrics(items, summary_keys)
                for qt, items in sorted(by_qtype.items())
            }

            if ds == "musique":
                by_hop: dict[str, list[dict[str, Any]]] = {}
                for r in rows:
                    hop_key = str(r.get("question_type") or "")[:4]
                    by_hop.setdefault(hop_key, []).append(r)
                musique_hops[m] = {
                    hk: _mean_metrics(items, summary_keys)
                    for hk, items in sorted(by_hop.items())
                }

            full_stats = _mean_metrics(full_recall_rows, ("exact_match", "f1", "contains_match", "sp_f1"))
            part_stats = _mean_metrics(partial_recall_rows, ("exact_match", "f1", "contains_match", "sp_f1"))
            bottleneck[ds][m] = {
                "total": len(rows),
                "full_recall_count": len(full_recall_rows),
                "full_recall_rate": len(full_recall_rows) / len(rows),
                "em_given_full_recall": full_stats["exact_match"],
                "f1_given_full_recall": full_stats["f1"],
                "partial_recall_count": len(partial_recall_rows),
                "em_given_partial_recall": part_stats["exact_match"],
                "f1_given_partial_recall": part_stats["f1"],
            }

    payload = {
        "musique_hop_breakdown": musique_hops,
        "question_type_breakdown": qtype_breakdown,
        "bottleneck_decomposition": bottleneck,
    }
    (exp_dir / "deep_dive_analysis.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with (exp_dir / "deep_dive_analysis.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["section", "dataset", "model", "group", "count", "em", "f1", "contains", "recall@10", "latency", "extra"])
        for m, hops in musique_hops.items():
            for hk, st in hops.items():
                w.writerow([
                    "musique_hop", "musique", m, hk, st["count"],
                    f"{st['exact_match']:.4f}", f"{st['f1']:.4f}", f"{st['contains_match']:.4f}",
                    f"{st['recall@10']:.4f}", f"{st['latency']:.2f}", "",
                ])
        for ds in DATASETS:
            for m, qts in qtype_breakdown[ds].items():
                for qt, st in qts.items():
                    w.writerow([
                        "question_type", ds, m, qt, st["count"],
                        f"{st['exact_match']:.4f}", f"{st['f1']:.4f}", f"{st['contains_match']:.4f}",
                        f"{st['recall@10']:.4f}", f"{st['latency']:.2f}", "",
                    ])
            for m, b in bottleneck[ds].items():
                w.writerow([
                    "bottleneck", ds, m, "recall@10==1.0", b["full_recall_count"],
                    f"{b['em_given_full_recall']:.4f}", f"{b['f1_given_full_recall']:.4f}", "", "", "",
                    f"rate={b['full_recall_rate']:.4f}",
                ])
                w.writerow([
                    "bottleneck", ds, m, "recall@10<1.0", b["partial_recall_count"],
                    f"{b['em_given_partial_recall']:.4f}", f"{b['f1_given_partial_recall']:.4f}", "", "", "",
                    "",
                ])
    return payload


def _discover_variant_jsons(ds_dir: Path) -> list[tuple[str, Path]]:
    variants: list[tuple[str, Path]] = []
    for vdir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
        matches = sorted(vdir.glob("bihypo/*/bihypo_*.json"))
        if not matches:
            raise FileNotFoundError(f"No BiHypoRAG result JSON under {vdir}")
        variants.append((vdir.name, matches[0]))
    return variants


def _bootstrap_pair(
    target: dict[str, dict[str, Any]],
    base: dict[str, dict[str, Any]],
    rng: np.random.Generator,
) -> dict[str, Any]:
    return {m: _bootstrap(_paired_diffs(target, base, m), rng) for m in COMPARE_METRICS}


def compute_ablation_summary(exp_dir: Path, ablation_dir: Path) -> dict[str, Any]:
    """Aggregate ablation metrics and paired bootstrap comparisons against Full BiHypoRAG."""
    rng = np.random.default_rng(SEED)
    summary: dict[str, Any] = {"n_boot": N_BOOT, "seed": SEED, "datasets": {}}

    for ds_dir in sorted(p for p in ablation_dir.iterdir() if p.is_dir()):
        ds = ds_dir.name
        full_path = exp_dir / ds / "bihypo" / ds / f"bihypo_{ds}.json"
        if not full_path.exists():
            raise FileNotFoundError(f"Full BiHypoRAG reference not found: {full_path}")
        _, full_by_id = _load(str(full_path))
        full_rows = json.loads(full_path.read_text(encoding="utf-8")).get("details") or []

        variants_data: dict[str, dict[str, Any]] = {
            "Full_BiHypoRAG": {"metrics": _mean_metrics(full_rows, ABLATION_METRICS), "vs_full": {}},
        }
        loaded_by_id: dict[str, dict[str, dict[str, Any]]] = {"Full_BiHypoRAG": full_by_id}

        for vname, vpath in _discover_variant_jsons(ds_dir):
            rows = json.loads(vpath.read_text(encoding="utf-8")).get("details") or []
            _, v_by_id = _load(str(vpath))
            loaded_by_id[vname] = v_by_id
            variants_data[vname] = {
                "path": str(vpath),
                "metrics": _mean_metrics(rows, ABLATION_METRICS),
                "vs_full": _bootstrap_pair(v_by_id, full_by_id, rng),
            }

        pairwise_pairs = [
            ("Full_vs_A2_base_plus_bridge", "Full_BiHypoRAG", "A2_base_plus_bridge"),
            ("Full_vs_A4_single_pass_graph", "Full_BiHypoRAG", "A4_single_pass_graph"),
            ("A4_single_pass_vs_A1_base", "A4_single_pass_graph", "A1_base_body_only"),
            ("A2_bridge_vs_A1_base", "A2_base_plus_bridge", "A1_base_body_only"),
            ("A4_single_pass_vs_A3_three_ch", "A4_single_pass_graph", "A3_three_ch_no_graph"),
            ("A4_sp_directional_vs_S1_sp_no_hop", "A4_single_pass_graph", "S1_sp_no_hop_next_only"),
            ("A4_sp_directional_vs_S2_sp_body_knn", "A4_single_pass_graph", "S2_sp_hop_body_knn"),
            ("A4_sp_directional_vs_S3_sp_sym_qplus", "A4_single_pass_graph", "S3_sp_hop_sym_qplus"),
        ]
        pairwise: dict[str, Any] = {}
        for label, left, right in pairwise_pairs:
            if left in loaded_by_id and right in loaded_by_id:
                pairwise[label] = _bootstrap_pair(loaded_by_id[left], loaded_by_id[right], rng)

        summary["datasets"][ds] = {"variants": variants_data, "pairwise": pairwise}

    (ablation_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (ablation_dir / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "variant", "n", *ABLATION_METRICS, "delta_em_vs_full", "p_em_vs_full", "delta_f1_vs_full", "p_f1_vs_full"])
        for ds, dval in summary["datasets"].items():
            for vname, vval in dval["variants"].items():
                m = vval["metrics"]
                vs_em = vval["vs_full"].get("exact_match", {})
                vs_f1 = vval["vs_full"].get("f1", {})
                w.writerow([
                    ds,
                    vname,
                    m["count"],
                    *[f"{m[k]:.4f}" if k != "latency" else f"{m[k]:.2f}" for k in ABLATION_METRICS],
                    f"{vs_em['mean_diff']:+.4f}" if "mean_diff" in vs_em else "",
                    f"{vs_em['p_value']:.6g}" if "p_value" in vs_em else "",
                    f"{vs_f1['mean_diff']:+.4f}" if "mean_diff" in vs_f1 else "",
                    f"{vs_f1['p_value']:.6g}" if "p_value" in vs_f1 else "",
                ])
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Deep-dive 3x4 analysis and ablation summary.")
    ap.add_argument("--exp-dir", default="data/results/exp_3x4", help="Main 3x4 benchmark directory.")
    ap.add_argument("--deep-dive", action="store_true", help="Compute 3x4 deep-dive hop/type/bottleneck analysis.")
    ap.add_argument("--ablation-dir", default="", help="Ablation results root directory.")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir)
    if args.deep_dive:
        dd = compute_deep_dive(exp_dir)
        print("=== MuSiQue Hop-Count Breakdown (EM / F1 / R@10) ===")
        for m, hops in dd["musique_hop_breakdown"].items():
            row = " | ".join(f"{hk}: {st['exact_match']:.4f}/{st['f1']:.4f}/{st['recall@10']:.4f}" for hk, st in hops.items())
            print(f"  {m:12s}: {row}")
        print("\n=== Retrieval vs Reasoning Bottleneck (R@10==1.0 rate | EM|R==1 | EM|R<1) ===")
        for ds, models in dd["bottleneck_decomposition"].items():
            print(f"  [{ds}]")
            for m, b in models.items():
                print(
                    f"    {m:12s}: full_R@10={b['full_recall_rate']:.4f} "
                    f"| EM|full={b['em_given_full_recall']:.4f} F1|full={b['f1_given_full_recall']:.4f} "
                    f"| EM|part={b['em_given_partial_recall']:.4f}"
                )

    if args.ablation_dir:
        ab_dir = Path(args.ablation_dir)
        ab = compute_ablation_summary(exp_dir, ab_dir)
        for ds, dval in ab["datasets"].items():
            print(f"\n=== Ablation Summary [{ds}] ===")
            for vname, vval in dval["variants"].items():
                m = vval["metrics"]
                vs_em = vval["vs_full"].get("exact_match", {})
                delta_str = f" (ΔEM={vs_em['mean_diff']:+.4f}, p={vs_em['p_value']:.4g})" if "mean_diff" in vs_em else ""
                print(
                    f"  {vname:24s} | EM={m['exact_match']:.4f} F1={m['f1']:.4f} Cont={m['contains_match']:.4f} "
                    f"R@10={m['recall@10']:.4f} Lat={m['latency']:.2f}s{delta_str}"
                )


if __name__ == "__main__":
    main()
