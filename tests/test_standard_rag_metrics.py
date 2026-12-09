"""Tests for standard deterministic multi-hop QA and IR metrics."""
import pytest

from utils.metrics import (
    calculate_contains_match,
    calculate_exact_match,
    calculate_retrieval_metrics,
    calculate_rouge_l,
    calculate_token_f1,
    evaluate_qa_response,
)


def test_qa_metrics_em_contains_f1_rougel():
    assert calculate_exact_match("The Christopher Nolan", "Christopher Nolan") == 1.0
    assert calculate_contains_match("He was Christopher Nolan.", "Christopher Nolan") == 1.0

    f1 = calculate_token_f1("Apple reported 394 billion in revenue.", "394 billion")
    assert f1["recall"] == pytest.approx(1.0)
    assert f1["f1"] == pytest.approx(0.5)

    rouge = calculate_rouge_l("The quick brown fox jumps", "quick brown fox")
    assert rouge == pytest.approx(6.0 / 7.0)


def test_retrieval_metrics_sp_f1_recall_at_k_mrr_ndcg():
    sources = [
        {"doc": "Distractor", "text": "Unrelated sentence."},
        {"doc": "Doc_A", "text": "X was built by Y."},
        {"doc": "Doc_B", "text": "Y was founded by Alice."},
    ]
    ir = calculate_retrieval_metrics(
        sources,
        supporting_docs=["Doc_A", "Doc_B"],
        supporting_facts=["X was built by Y.", "Y was founded by Alice."],
    )
    assert ir["recall@2"] == pytest.approx(0.5)
    assert ir["recall@5"] == pytest.approx(1.0)
    assert ir["recall@10"] == pytest.approx(1.0)
    assert ir["sp_recall"] == pytest.approx(1.0)
    assert ir["sp_precision"] == pytest.approx(2.0 / 3.0)
    assert ir["sp_f1"] == pytest.approx(0.8)
    assert ir["mrr@10"] == pytest.approx(0.5)
    assert ir["fact_recall@10"] == pytest.approx(1.0)
    assert 0.0 < ir["ndcg@10"] < 1.0


def test_evaluate_qa_response_end_to_end():
    res = evaluate_qa_response(
        response="Alice",
        ground_truth="Alice",
        retrieved_sources=[{"doc": "Doc_A", "text": "Y was founded by Alice."}],
        supporting_docs=["Doc_A"],
        supporting_facts=["Y was founded by Alice."],
    )
    assert res["exact_match"] == 1.0
    assert res["f1"] == 1.0
    assert res["sp_f1"] == 1.0
    assert res["recall@2"] == 1.0
    assert res["abstained"] == 0.0
