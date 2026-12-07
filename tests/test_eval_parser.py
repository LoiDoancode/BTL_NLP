"""
Unit tests cơ bản cho Triplet Parser & Evaluation Metrics.
Owner: Bùi Thị Bích Phượng (24021601)
"""

<<<<<<< Updated upstream
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.parser import parse_triplet, deduplicate_triples, normalize_triple
=======
from eval.parser import clean_text, deduplicate_triples, normalize_triple, parse_triplet
>>>>>>> Stashed changes


def test_parse_valid_triplet():
    text = "(Alan Bean | mission | Apollo 12)"
    result = parse_triplet(text)
    assert result == [
        ("Alan Bean", "mission", "Apollo 12")
    ]

def test_parse_multiple_triples():
    text = """
    (Alan Bean | mission | Apollo 12)
    (Apollo 12 | operator | NASA)
    """
    result = parse_triplet(text)
    assert len(result) == 2

def test_parse_special_tokens():
    text = """
    [BOS]
    (Alan Bean | mission | Apollo 12)
    [EOS]
    """
    result = parse_triplet(text)
    assert len(result) == 1

def test_invalid_triplet():
    text = "(Alan Bean | mission)"
    assert parse_triplet(text) == []

<<<<<<< Updated upstream
def test_empty_input():
=======
def test_parse_qwen_chatml_and_llama_header_tokens() -> None:
    qwen_output = (
        "<|im_start|>assistant<|channel|>final<|im_sep|>"
        "(Alan_Bean | mission | Apollo_12)<|im_end|>"
    )
    llama_output = (
        "<|begin_of_text|><|start_header_id|>assistant<|end_header_id|>"
        "(NASA | operator | Apollo_12)<|eot_id|>"
    )

    assert parse_triplet(qwen_output) == [("Alan_Bean", "mission", "Apollo_12")]
    assert parse_triplet(llama_output) == [("NASA", "operator", "Apollo_12")]
    assert "<|" not in clean_text(qwen_output)
    assert "<|" not in clean_text(llama_output)


def test_strip_unknown_model_control_tokens() -> None:
    assert clean_text("before <|future_model_token|> after") == "before after"


def test_invalid_triplet() -> None:
    assert parse_triplet("(Alan Bean | mission)") == []


def test_empty_input() -> None:
>>>>>>> Stashed changes
    assert parse_triplet("") == []

def test_normalize_triple():
    triple = ("Alan Bean", "mission", "Apollo 12")
    normalized = normalize_triple(triple)
    assert normalized == ("alan bean", "mission", "apollo 12")

def test_deduplicate_triples():
    triples = [
        ("Alan Bean", "mission", "Apollo 12"),
        ("Alan Bean", "mission", "Apollo 12"),
        ("Apollo 12", "operator", "NASA")
    ]
<<<<<<< Updated upstream
    deduplicated = deduplicate_triples(triples)
    assert len(deduplicated) == 2


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
=======
    assert len(deduplicate_triples(triples)) == 2


def test_parser_keeps_valid_triples_and_deduplicates_normalized_duplicates() -> None:
    text = (
        "(Aarhus_Airport | cityServed | Aarhus) | "
        "(Aarhus Airport | cityServed | Aarhus)"
    )
    parsed = parse_triplet(text)
    assert len(parsed) == 2
    assert deduplicate_triples(parsed) == [
        ("Aarhus_Airport", "cityServed", "Aarhus")
    ]


def test_parser_returns_no_triples_for_unparseable_output() -> None:
    assert parse_triplet("Here is my answer, but no tuple follows.") == []
    assert parse_triplet("(subject | predicate)") == []
>>>>>>> Stashed changes
