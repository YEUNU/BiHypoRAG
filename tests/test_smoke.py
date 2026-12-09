"""Structural invariant & AGENTS.md compliance tests for BiHypoRAG."""
import importlib
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def _all_python_sources():
    skip_dirs = {"__pycache__", ".venv", ".git", "node_modules", "third_party"}
    for path in REPO_ROOT.rglob("*.py"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.name == "test_smoke.py":
            continue
        yield path


def test_graphrag_uses_direct_module_structure():
    from models.bihypo.graphrag import GraphRAG

    assert len(GraphRAG.__mro__) <= 3
    rag = GraphRAG(strategy="bihypo")
    assert hasattr(rag, "indexer")
    assert hasattr(rag, "retriever")
    assert hasattr(GraphRAG, "run_workflow")


def test_legacy_modules_are_gone():
    for mod in (
        "models.bihypo.quality_gates",
        "models.prehypo",
        "models.hyporeflect",
        "models.agentic_core",
        "utils.ocr_tools",
        "utils.batch_judge",
        "utils.tool_definitions",
        "utils.parsers",
        "utils.io",
        "utils.formatters",
        "core.schemas",
    ):
        try:
            importlib.import_module(mod)
        except ImportError:
            continue
        raise AssertionError(f"Obsolete module still importable: {mod}")


def test_centralized_config_only_core_config_reads_env():
    offenders = []
    env_pat = re.compile(r"\b(os\.environ|os\.getenv|load_dotenv)\b")
    for path in _all_python_sources():
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel == "core/config.py" or rel.startswith("tests/"):
            continue
        src = path.read_text(encoding="utf-8")
        if env_pat.search(src):
            offenders.append(rel)
    assert not offenders, f"os.environ/load_dotenv found outside core/config.py: {offenders}"


def test_no_forbidden_vlm_judge_legacy_or_infra_refs():
    forbidden = (
        re.compile(r"\bUSE_RERANKER\b"),
        re.compile(r"\bHOP_MODE\b"),
        re.compile(r"\bsummarize_document\b"),
        re.compile(r"@@ANSWER:"),
        re.compile(r"\bABSTAIN_SCORE_THRESHOLD\b"),
        re.compile(r"\bHOP_COSINE_THRESHOLD\b"),
        re.compile(r"\bSTAGE2_SCORE_THRESHOLD\b"),
        re.compile(r"\bSIMILARITY_THRESHOLD\b"),
        re.compile(r"\bmodels\.prehypo\b"),
        re.compile(r"\bmodels\.hyporeflect\b"),
        re.compile(r"\bgenerate_with_image\b"),
        re.compile(r"\bjudge_client\b"),
        re.compile(r"\bgenerate_eval_json\b"),
        re.compile(r"\bocr_tools\b"),
        re.compile(r"\bbatch_judge\b"),
        re.compile(r"192\.168\."),
        re.compile(r"1q2w3e4r"),
    )
    offenders = []
    for path in _all_python_sources():
        src = path.read_text(encoding="utf-8")
        for pat in forbidden:
            if pat.search(src):
                offenders.append((path.relative_to(REPO_ROOT).as_posix(), pat.pattern))
    assert not offenders, f"Forbidden references found: {offenders}"


def test_baselines_importable():
    from models.naive.naive_rag import NaiveRAG  # noqa: F401


def test_config_snapshot_has_no_secrets():
    from core.config import RAGConfig

    snap = RAGConfig.snapshot()
    assert snap["EMBEDDING_DIMENSIONS"] == 2560
    for key in snap:
        assert not any(tok in key for tok in ("KEY", "PASSWORD", "URL"))
