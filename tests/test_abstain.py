"""Tests for deterministic abstain-phrase detection."""
import pytest

from utils.abstain import ABSTAIN_PHRASES, is_abstain


@pytest.mark.parametrize("text", [
    "Insufficient evidence to determine the answer.",
    "I do not know based on the provided context.",
    "I don't know.",
    "The answer cannot be determined from the passage.",
    "The context does not contain the requested figure.",
    "No information about this event is provided.",
    "Unable to find relevant information in the corpus.",
])
def test_is_abstain_recognizes_phrase(text):
    assert is_abstain(text)


@pytest.mark.parametrize("text", [
    "Apple's FY2022 revenue was $394 billion.",
    "Christopher Nolan directed Inception in 2010.",
    "Both cities are located in California.",
])
def test_is_abstain_rejects_substantive_answer(text):
    assert not is_abstain(text)


def test_is_abstain_edge_cases():
    assert is_abstain("INSUFFICIENT EVIDENCE") is True
    assert is_abstain(None) is False
    assert is_abstain("") is False
    assert "insufficient evidence" in ABSTAIN_PHRASES
