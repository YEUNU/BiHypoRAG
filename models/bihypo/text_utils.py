"""Pure text normalization, query escaping, vector similarity, and context formatting utilities."""
import re
import unicodedata
from typing import Any

import numpy as np


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def normalize_term(value: str) -> str:
    if not value:
        return ""
    norm = unicodedata.normalize("NFKC", str(value)).lower()
    norm = re.sub(r"[_\-]+", " ", norm)
    return re.sub(r"\s+", " ", norm).strip()


def sanitize_fulltext_query(value: str) -> str:
    if not value:
        return ""
    norm = unicodedata.normalize("NFKC", str(value))
    norm = re.sub(r"[+\-!(){}\[\]^\"~*?:\\/|&`]", " ", norm)
    return re.sub(r"\s+", " ", norm).strip()[:512]


def dedupe_preserve_order(values: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for raw in values:
        text = str(raw or "").strip()
        if not text:
            continue
        key = re.sub(r"\s+", " ", text.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        unique.append(text)
    return unique


def node_identity(node: dict[str, Any]) -> str:
    node_id = str(node.get("id", "") or "").strip()
    if node_id:
        return node_id
    return f"{node.get('title', '')}:{node.get('source', '')}:{node.get('sent_id', -1)}"


def build_context_from_nodes(nodes: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[[{node.get('title', 'Unknown')}, Chunk {node.get('sent_id', 0)}]]\n{node.get('text', '')}"
        for node in nodes
    )
