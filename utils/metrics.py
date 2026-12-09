"""Standard deterministic RAG evaluation metrics (zero LLM judge).

QA metrics:
- Exact Match (`exact_match`), Contains/SubEM (`contains_match`),
  Token F1 / Precision / Recall (`f1`, `precision`, `recall`), ROUGE-L (`rouge_l`).

Retrieval / Evidence metrics:
- Supporting-document Recall@K (`recall@2`, `recall@5`, `recall@10`),
  Supporting-Fact F1 over retrieved documents (`sp_precision`, `sp_recall`, `sp_f1`),
  MRR@10 (`mrr@10`), MAP@10 (`map@10`), nDCG@10 (`ndcg@10`), `doc_match`,
  and fact-level `fact_recall@10`.
"""
from collections import Counter
import math
import re
import string
from typing import Any, Optional

from utils.abstain import is_abstain


_BOXED_RE = re.compile(r"\\boxed\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}")
_FINAL_LABEL_RE = re.compile(r"(?is)(?:final\s+answer|answer)\s*:?\s*(.+?)(?:\n\n|\Z)")


def normalize_answer(s: str) -> str:
    """Standard HotpotQA / SQuAD answer normalization."""
    if not s:
        return ""
    lowered = str(s).lower()
    no_punc = "".join(ch for ch in lowered if ch not in set(string.punctuation))
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punc)
    return " ".join(no_articles.split())


def extract_eval_answer(response: str) -> str:
    """Extract \\boxed{...} or Final Answer span if present."""
    text = str(response or "").strip()
    if not text:
        return ""
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].strip()
    matches = _FINAL_LABEL_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return text


def calculate_exact_match(prediction: str, ground_truth: str) -> float:
    p = normalize_answer(prediction)
    g = normalize_answer(ground_truth)
    return 1.0 if (p and g and p == g) else 0.0


def calculate_contains_match(prediction: str, ground_truth: str) -> float:
    p = normalize_answer(prediction)
    g = normalize_answer(ground_truth)
    return 1.0 if (p and g and g in p) else 0.0


def calculate_token_f1(prediction: str, ground_truth: str) -> dict[str, float]:
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    f1 = (2.0 * precision * recall) / (precision + recall)
    return {"f1": f1, "precision": precision, "recall": recall}


def calculate_rouge_l(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return 0.0
    m, n = len(pred_tokens), len(gt_tokens)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if pred_tokens[i - 1] == gt_tokens[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return (2.0 * prec * rec) / (prec + rec)


def _normalize_doc_key(value: str) -> str:
    lowered = re.sub(r"\.(txt|md|json)$", "", str(value or "").lower().strip())
    lowered = re.sub(r"__[0-9a-f]{8}$", "", lowered)
    return re.sub(r"[^a-z0-9]+", "", lowered)


def _source_doc_key(source: Any) -> str:
    if isinstance(source, dict):
        return _normalize_doc_key(str(source.get("doc") or source.get("title") or ""))
    if isinstance(source, (list, tuple)) and source:
        return _normalize_doc_key(str(source[0]))
    if isinstance(source, str):
        return _normalize_doc_key(source)
    return ""


def _source_text(source: Any) -> str:
    if isinstance(source, dict):
        return str(source.get("text", "") or "")
    if isinstance(source, (list, tuple)) and len(source) >= 3:
        return str(source[2] or "")
    if isinstance(source, str):
        return source
    return ""


def _fact_matches_chunk(fact_norm: str, chunk_norm: str) -> bool:
    if not fact_norm or not chunk_norm:
        return False
    return (fact_norm in chunk_norm) or (chunk_norm in fact_norm)


def calculate_retrieval_metrics(
    retrieved_sources: list[Any],
    supporting_docs: Optional[list[str]] = None,
    supporting_facts: Optional[list[str]] = None,
    ks: tuple[int, ...] = (2, 5, 10),
) -> dict[str, float]:
    """Compute standard IR metrics over retrieved documents and supporting facts."""
    metrics: dict[str, float] = {f"recall@{k}": 0.0 for k in ks}
    metrics.update({
        "sp_precision": 0.0,
        "sp_recall": 0.0,
        "sp_f1": 0.0,
        "mrr@10": 0.0,
        "map@10": 0.0,
        "ndcg@10": 0.0,
        "doc_match": 0.0,
        "fact_recall@10": 0.0,
    })

    gold_docs = [_normalize_doc_key(d) for d in (supporting_docs or []) if _normalize_doc_key(d)]
    gold_doc_set = list(dict.fromkeys(gold_docs))
    gold_facts = [normalize_answer(f) for f in (supporting_facts or []) if normalize_answer(f)]

    if not retrieved_sources:
        return metrics

    ret_doc_keys = [_source_doc_key(s) for s in retrieved_sources]
    ret_doc_unique = list(dict.fromkeys(k for k in ret_doc_keys if k))

    if gold_doc_set:
        gold_set = set(gold_doc_set)
        ret_set = set(ret_doc_unique)
        tp = len(gold_set & ret_set)
        sp_prec = tp / len(ret_set) if ret_set else 0.0
        sp_rec = tp / len(gold_set)
        sp_f1 = (2.0 * sp_prec * sp_rec / (sp_prec + sp_rec)) if (sp_prec + sp_rec) > 0.0 else 0.0
        metrics["sp_precision"] = sp_prec
        metrics["sp_recall"] = sp_rec
        metrics["sp_f1"] = sp_f1
        metrics["doc_match"] = 1.0 if tp > 0 else 0.0

        for k in ks:
            top_k_docs = set(d for d in ret_doc_keys[:k] if d)
            metrics[f"recall@{k}"] = len(gold_set & top_k_docs) / len(gold_set)

        covered_docs: set[str] = set()
        first_rank: Optional[int] = None
        relevant_hits = 0
        ap_sum = 0.0
        dcg = 0.0
        for rank, dk in enumerate(ret_doc_keys[:10], start=1):
            if dk and dk in gold_set and dk not in covered_docs:
                covered_docs.add(dk)
                relevant_hits += 1
                if first_rank is None:
                    first_rank = rank
                ap_sum += relevant_hits / rank
                dcg += 1.0 / math.log2(rank + 1)

        ideal_hits = min(10, len(gold_set))
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
        metrics["mrr@10"] = (1.0 / first_rank) if first_rank else 0.0
        metrics["map@10"] = ap_sum / len(gold_set)
        metrics["ndcg@10"] = (dcg / idcg) if idcg > 0.0 else 0.0

    if gold_facts:
        top10_texts = [normalize_answer(_source_text(s)) for s in retrieved_sources[:10]]
        fact_hits = sum(1 for gf in gold_facts if any(_fact_matches_chunk(gf, cn) for cn in top10_texts))
        metrics["fact_recall@10"] = fact_hits / len(gold_facts)

    return metrics


def evaluate_qa_response(
    response: str,
    ground_truth: str,
    retrieved_sources: list[Any],
    supporting_docs: Optional[list[str]] = None,
    supporting_facts: Optional[list[str]] = None,
    answer_aliases: Optional[list[str]] = None,
) -> dict[str, float]:
    """Evaluate one QA prediction using standard deterministic QA and IR metrics."""
    pred_clean = extract_eval_answer(response)
    gt_clean = str(ground_truth or "").strip()
    gold_answers = list(dict.fromkeys([gt_clean] + [str(a).strip() for a in (answer_aliases or []) if str(a).strip()]))
    gold_answers = [g for g in gold_answers if g] or [gt_clean]
    abstained = 1.0 if is_abstain(pred_clean) else 0.0

    if gt_clean and is_abstain(gt_clean):
        qa_metrics = {
            "exact_match": abstained,
            "contains_match": abstained,
            "f1": abstained,
            "precision": abstained,
            "recall": abstained,
            "rouge_l": abstained,
            "abstained": abstained,
            "answer_attempted": 0.0 if abstained else 1.0,
        }
    else:
        em = max(calculate_exact_match(pred_clean, g) for g in gold_answers)
        contains = max(calculate_contains_match(pred_clean, g) for g in gold_answers)
        f1_dict = max((calculate_token_f1(pred_clean, g) for g in gold_answers), key=lambda d: d["f1"])
        rouge_l = max(calculate_rouge_l(pred_clean, g) for g in gold_answers)
        qa_metrics = {
            "exact_match": em,
            "contains_match": contains,
            "f1": f1_dict["f1"],
            "precision": f1_dict["precision"],
            "recall": f1_dict["recall"],
            "rouge_l": rouge_l,
            "abstained": abstained,
            "answer_attempted": 0.0 if abstained else 1.0,
        }

    retrieval_metrics = calculate_retrieval_metrics(
        retrieved_sources=retrieved_sources,
        supporting_docs=supporting_docs,
        supporting_facts=supporting_facts,
    )
    return {**qa_metrics, **retrieval_metrics}
