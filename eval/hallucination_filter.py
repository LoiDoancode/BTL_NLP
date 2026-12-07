"""
Entity Hallucination Filter: lọc bỏ các bộ ba bịa đặt thực thể không có cơ sở từ văn bản đầu vào.
Owner: Bùi Thị Bích Phượng (24021601)
"""


import re
import re
from typing import Any

from .parser import Triple


class RejectedTriple(TypedDict):
    triple: Triple
    subject_found: bool
    object_found: bool


class HallucinationFilterResult(TypedDict):
    valid: list[Triple]
    rejected: list[RejectedTriple]


_ISO_DATE_RE = re.compile(
    r"\b(?P<year>\d{4})[-/](?P<month>\d{1,2})[-/](?P<day>\d{1,2})\b"
)
_MONTH_DAY_YEAR_RE = re.compile(
    r"\b(?P<month>[A-Za-z]+)\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?[,]?\s+"
    r"(?P<year>\d{4})\b",
    flags=re.IGNORECASE,
)
_DAY_MONTH_YEAR_RE = re.compile(
    r"\b(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+(?P<month>[A-Za-z]+)[,]?\s+"
    r"(?P<year>\d{4})\b",
    flags=re.IGNORECASE,
)
_MONTH_NUMBERS = {
    name.casefold(): month
    for month in range(1, 13)
    for name in (calendar.month_name[month], calendar.month_abbr[month])
}
_NUMBER_PATTERN = r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?"
_NUMBER_UNIT_RE = re.compile(
    rf"(?<!\w)(?P<number>{_NUMBER_PATTERN})"
    r"(?:\s*(?:\(\s*(?P<unit_in_parens>[A-Za-z%]+)\s*\)|(?P<unit>[A-Za-z%]+)))?"
    r"(?!\w)",
    flags=re.IGNORECASE,
)
_NUMERIC_ENTITY_RE = re.compile(
    rf"^\s*(?P<number>{_NUMBER_PATTERN})"
    r"(?:\s*(?:\(\s*(?P<unit_in_parens>[A-Za-z%]+)\s*\)|(?P<unit>[A-Za-z%]+)))?\s*$",
    flags=re.IGNORECASE,
)
_UNIT_ALIASES = {
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "cm": "cm",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "m": "m",
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "mm": "mm",
    "kilometer": "km",
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
    "km": "km",
    "foot": "ft",
    "feet": "ft",
    "ft": "ft",
    "inch": "in",
    "inches": "in",
    "in": "in",
    "kilogram": "kg",
    "kilograms": "kg",
    "kg": "kg",
    "pound": "lb",
    "pounds": "lb",
    "lb": "lb",
    "lbs": "lb",
    "percent": "%",
    "percentage": "%",
    "%": "%",
}


def normalize_entity(text: str) -> str:
    """
    Normalize an entity for matching
    """
    return re.sub(
        r"\s+",
        " ",
        text.casefold()
    ).strip()

def entity_exists(entity: str, source_text: str) -> bool:
    """
    Check whether an entity occurs in source text.
    Use word boundaries to avoid partial-word matches.
    """Chuẩn hóa thực thể (đổi '_' thành khoảng trắng, gộp khoảng trắng, casefold)."""
    return re.sub(r"\s+", " ", text.replace("_", " ").casefold()).strip()


def entity_exists(entity: str, source_text: str) -> bool:
    """
    Kiểm tra thực thể có xuất hiện trong văn bản nguồn không (dùng word boundary).
    """
    norm_entity = normalize_entity(entity)
    norm_source = normalize_entity(source_text)
    if not norm_entity:
        return False
    pattern = (
        r"(?<!\w)"
        + re.escape(entity)
        + r"(?!\w)"
    )
    return re.search(pattern, source) is not None

def filter_hallucinated_triples(
    triples: list[Triple],
    source_text: str,
) -> dict[str, list[Any]]:
    """
    Loại bỏ các bộ ba có subject hoặc object không thể đối chiếu trong văn bản đầu vào.
    """
    valid: list[Triple] = []
    rejected: list[dict[str, Any]] = []
    for triple in triples:
        subject, predicate, obj = triple
        subject_found = entity_exists(
            subject, source_text
        )
        object_found = entity_exists(
            obj, source_text
        )
        subject, _predicate, obj = triple
        subject_found = entity_exists(subject, source_text)
        object_found = entity_exists(obj, source_text)
        if subject_found and object_found:
            valid.append(triple)
        else:
            rejected.append(
                {
                    "triple": triple,
                    "subject_found": subject_found,
                    "object_found": object_found,
                }
            )
    return {
        "valid": valid,
        "rejected": rejected,
    }
