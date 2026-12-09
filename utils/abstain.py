"""Abstain-phrase detection for deterministic non-answer recognition."""
from __future__ import annotations

ABSTAIN_PHRASES: tuple[str, ...] = (
    "insufficient evidence",
    "insufficient information",
    "i do not know",
    "i don't know",
    "do not know",
    "cannot be determined",
    "cannot determine",
    "unable to determine",
    "not determinable",
    "not provided in the context",
    "not specified in the context",
    "not stated in the context",
    "not mentioned in the context",
    "no information",
    "the context does not contain",
    "the context does not mention",
    "the context does not include",
    "the context does not provide",
    "context provides no",
    "context lacks",
    "unable to find relevant information",
    "unable to find",
    "no relevant information",
)


def is_abstain(text) -> bool:
    """Return True if `text` contains a recognized abstention phrase."""
    return any(phrase in str(text or "").lower() for phrase in ABSTAIN_PHRASES)
