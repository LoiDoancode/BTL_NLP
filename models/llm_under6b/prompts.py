"""
Prompt templates cho Text-to-Triples & Entity-Guided CoT Prompting.
Owner: Nguyễn Chí Phong (24020268)
"""

<<<<<<< Updated upstream
=======
import json
import re
from pathlib import Path

from eval.parser import Triple, deduplicate_triples, parse_triplet, strip_special_tokens

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")


def clean_entity(value: str) -> str:
    """Chuẩn hóa tên thực thể/giá trị: bỏ gạch dưới, dấu ngoặc kép thừa và khoảng trắng thừa."""
    text = value.replace("_", " ").strip()
    text = " ".join(text.split())
    while len(text) >= 2 and (
        (text.startswith('"') and text.endswith('"'))
        or (text.startswith("''") and text.endswith("''"))
        or (text.startswith("'") and text.endswith("'"))
    ):
        if text.startswith("''") and text.endswith("''") and len(text) >= 4:
            text = text[2:-2].strip()
        else:
            text = text[1:-1].strip()
    if text.startswith("''"):
        text = text[2:].strip()
    if text.endswith("''"):
        text = text[:-2].strip()
    if text.startswith('"') or text.endswith('"'):
        text = text.strip('"').strip()
    return " ".join(text.split())


def clean_predicate(value: str) -> str:
    """Chuẩn hóa tên quan hệ (giữ nguyên định dạng camelCase của WebNLG+)."""
    text = value.strip().strip('"').strip("'").strip()
    return " ".join(text.split())


def clean_triple(subject: str, predicate: str, obj: str) -> Triple:
    """Chuẩn hóa một bộ ba (Subject, Predicate, Object)."""
    return (clean_entity(subject), clean_predicate(predicate), clean_entity(obj))


def parse_llm_triples(raw_output: str) -> tuple[list[tuple[str, str, str]], bool]:
    """Strip chat template/special tokens của LLM về danh sách (s, p, o) đã deduplicate."""
    if not raw_output or not raw_output.strip():
        return [], True

    text = strip_special_tokens(raw_output).replace("<sep>", "\n")

    parsed: list[tuple[str, str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue
        if line.lower().startswith(("entities:", "triples:", "output:", "answer:")):
            continue
        line = _BULLET_PREFIX_RE.sub("", line).strip()

        parenthesized = parse_triplet(line)
        if parenthesized:
            parsed.extend(clean_triple(*triple) for triple in parenthesized)
            continue

        parts = [part.strip() for part in line.split("|")]
        if len(parts) == 3:
            parsed.append(clean_triple(parts[0], parts[1], parts[2]))

    unique = deduplicate_triples(
        [triple for triple in parsed if all(part.strip() for part in triple)]
    )
    return unique, len(unique) == 0


SYSTEM_PROMPT_STANDARD = (
    "You are an expert Information Extraction system. "
    "Extract all factual relational triples from the input text strictly in the format "
    "(Subject | Predicate | Object), one triple per line. "
    "Do not hallucinate or add any extra explanation."
)

SYSTEM_PROMPT_COT = (
    "You are an expert Information Extraction system. "
    "First list the key entities and values present in the input text, "
    "then extract all factual relational triples strictly in the format "
    "(Subject | Predicate | Object), one triple per line. Do not hallucinate."
)

DEFAULT_FEW_SHOT_EXAMPLES: list[dict] = [
    {
        "text": "Abilene, Texas is in the United States.",
        "triples": [("Abilene, Texas", "country", "United States")],
        "entities": ["Abilene, Texas", "United States"],
    },
    {
        "text": (
            "546m above sea level, the length of the 1st runway at "
            "Abilene Regional airport is 3678 feet."
        ),
        "triples": [
            ("Abilene Regional Airport", "1stRunwayLengthFeet", "3678"),
            ("Abilene Regional Airport", "elevationAboveTheSeaLevel", "546"),
        ],
        "entities": ["Abilene Regional Airport", "3678", "546"],
    },
    {
        "text": (
            "Abilene Regional Airport serves the city of Abilene in "
            "Jones County, Texas, United States."
        ),
        "triples": [
            ("Abilene Regional Airport", "cityServed", "Abilene, Texas"),
            ("Abilene, Texas", "country", "United States"),
            ("Abilene, Texas", "isPartOf", "Jones County, Texas"),
        ],
        "entities": [
            "Abilene Regional Airport",
            "Abilene, Texas",
            "United States",
            "Jones County, Texas",
        ],
    },
]

>>>>>>> Stashed changes

def format_prompt(text: str, use_cot: bool = False) -> str:
    raise NotImplementedError
