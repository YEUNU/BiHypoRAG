"""Fixed-window sentence chunking and parallel Q-/Q+ knowledge mapping."""
import asyncio
import hashlib
import json
import os
import re
from typing import Any, Optional

from core.config import RAGConfig
from utils.prompts import HYPO_MAPPING_FORMAT, HYPO_MAPPING_PROMPT


_CACHE_VERSION = "v2"


def _ablation_signature() -> str:
    return f"qm={int(RAGConfig.ABLATION_Q_MINUS)}-qp={int(RAGConfig.ABLATION_Q_PLUS)}"


def _cache_path(corpus_tag: str, source: str, content: str) -> str:
    digest = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:16]
    safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", corpus_tag or "default")
    safe_src = re.sub(r"[^A-Za-z0-9_.-]+", "_", source or "doc")
    return os.path.join(RAGConfig.CHUNK_CACHE_DIR, _CACHE_VERSION, safe_tag, f"{safe_src}__{digest}__{_ablation_signature()}.json")


def _load_cache(corpus_tag: str, source: str, content: str) -> Optional[dict[str, Any]]:
    if not RAGConfig.CHUNK_CACHE_ENABLED:
        return None
    path = _cache_path(corpus_tag, source, content)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "chunks" not in data:
        raise ValueError(f"Corrupt chunk cache payload at {path}")
    return data


def _save_cache(corpus_tag: str, source: str, content: str, payload: dict[str, Any]) -> None:
    if not RAGConfig.CHUNK_CACHE_ENABLED:
        return
    path = _cache_path(corpus_tag, source, content)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    os.replace(tmp, path)


def parse_document_text(filename: str, content: str) -> tuple[str, list[str]]:
    """Extract document title and sentence list from pure text content."""
    lines = content.splitlines()
    title = os.path.splitext(os.path.basename(filename))[0] if filename else "Unknown"
    start_idx = 0
    if lines and lines[0].startswith(("Title: ", "Document: ")):
        title = lines[0].split(": ", 1)[1].strip() or title
        start_idx = 1
    body = "\n".join(lines[start_idx:]).strip()
    if not body:
        return title, []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()]
    return title, sentences


async def _map_chunk(indexing_llm, chunk_text: str, title: str) -> dict[str, Any]:
    prompt = HYPO_MAPPING_PROMPT.format(chunk=chunk_text, title=title)
    messages = [{"role": "user", "content": prompt}, {"role": "user", "content": HYPO_MAPPING_FORMAT}]
    data = await indexing_llm.generate_json(messages, apply_default_sampling=False)
    return {
        "q_minus": data.get("q_minus", []),
        "q_plus": data.get("q_plus", []),
        "summary": str(data.get("summary", "") or ""),
    }


async def extract_knowledge(
    indexing_llm,
    content: str,
    source: str = "",
    corpus_tag: str = "default",
) -> dict[str, Any]:
    """Chunk a document into fixed sentence windows and annotate each chunk with Q-/Q+ questions in parallel."""
    cached = _load_cache(corpus_tag, source, content)
    if cached is not None:
        return cached

    title, sentences = parse_document_text(source, content)
    if not sentences:
        return {"title": title, "chunks": []}

    max_sents = max(1, RAGConfig.MAX_CHUNK_SENTENCES)
    chunk_texts = [" ".join(sentences[i : i + max_sents]) for i in range(0, len(sentences), max_sents)]

    sem = asyncio.Semaphore(RAGConfig.MAX_CONCURRENT_LLM_CALLS)

    async def _run_one(sent_id: int, ctext: str) -> dict[str, Any]:
        async with sem:
            mapped = await _map_chunk(indexing_llm, ctext, title)
        return {
            "sent_id": sent_id,
            "title": title,
            "text": ctext,
            "q_minus": mapped["q_minus"],
            "q_plus": mapped["q_plus"],
            "summary": mapped["summary"],
        }

    chunks = await asyncio.gather(*[_run_one(i, t) for i, t in enumerate(chunk_texts)])
    knowledge = {"title": title, "chunks": chunks}
    _save_cache(corpus_tag, source, content, knowledge)
    return knowledge
