"""
Entity Hallucination Filter: lọc bỏ các bộ ba bịa đặt thực thể không có cơ sở từ văn bản đầu vào.
Owner: Bùi Thị Bích Phượng (24021601)
"""

<<<<<<< Updated upstream

import re
=======
import calendar
import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import TypedDict
>>>>>>> Stashed changes

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from parser import Triple
else:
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
<<<<<<< Updated upstream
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
=======
    """Normalize case, underscores, and punctuation for surface-form matching."""
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("_", " ")
    normalized = re.sub(r"[^\w]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _date_values(text: str) -> set[date]:
    values: set[date] = set()
    for match in _ISO_DATE_RE.finditer(text):
        try:
            values.add(
                date(
                    int(match.group("year")),
                    int(match.group("month")),
                    int(match.group("day")),
                )
            )
        except ValueError:
            continue

    for pattern in (_MONTH_DAY_YEAR_RE, _DAY_MONTH_YEAR_RE):
        for match in pattern.finditer(text):
            month = _MONTH_NUMBERS.get(match.group("month").casefold())
            if month is None:
                continue
            try:
                values.add(
                    date(
                        int(match.group("year")),
                        month,
                        int(match.group("day")),
                    )
                )
            except ValueError:
                continue
    return values


def _decimal_value(value: str) -> Decimal | None:
    try:
        return Decimal(value.replace(",", "")).normalize()
    except InvalidOperation:
        return None


def _canonical_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    normalized = unit.casefold()
    return _UNIT_ALIASES.get(normalized, normalized)


def _quantity_values(text: str) -> set[tuple[Decimal, str | None]]:
    quantities: set[tuple[Decimal, str | None]] = set()
    for match in _NUMBER_UNIT_RE.finditer(text):
        number = _decimal_value(match.group("number"))
        if number is None:
            continue
        unit = match.group("unit_in_parens") or match.group("unit")
        quantities.add((number, _canonical_unit(unit)))
    return quantities


def entity_exists(entity: str, source_text: str) -> bool:
    """
    Check a normalized surface form, common date representation, or numeric unit.
>>>>>>> Stashed changes
    """
    entity = normalize_entity(entity)
    source = normalize_entity(source_text)
    if not entity:
        return False
<<<<<<< Updated upstream
    pattern = (
        r"(?<!\w)"
        + re.escape(entity)
        + r"(?!\w)"
    )
    return re.search(pattern, source) is not None

def filter_hallucinated_triples(
        triples: list[Triple],
        source_text: str
):
    """
    Remove triples whose subject or object cannot be grounded in the source text.
    """
    valid = []
    rejected = []
    for triple in triples:
        subject, predicate, obj = triple
        subject_found = entity_exists(
            subject, source_text
        )
        object_found = entity_exists(
            obj, source_text
        )
=======
    if f" {norm_entity} " in f" {norm_source} ":
        return True

    entity_dates = _date_values(entity)
    if entity_dates and entity_dates.intersection(_date_values(source_text)):
        return True

    numeric_match = _NUMERIC_ENTITY_RE.fullmatch(entity)
    if numeric_match is None:
        return False
    entity_number = _decimal_value(numeric_match.group("number"))
    if entity_number is None:
        return False
    entity_unit = _canonical_unit(
        numeric_match.group("unit_in_parens") or numeric_match.group("unit")
    )
    source_quantities = _quantity_values(source_text)
    if entity_unit is None:
        return any(number == entity_number for number, _ in source_quantities)
    return (entity_number, entity_unit) in source_quantities


def filter_hallucinated_triples(
    triples: list[Triple],
    source_text: str,
) -> HallucinationFilterResult:
    """
    Keep triples whose subject and object surface forms occur in the source text.

    This is an entity-grounding heuristic; it does not verify whether the relation
    between the entities is supported by the text.
    """
    valid: list[Triple] = []
    rejected: list[RejectedTriple] = []
    for triple in triples:
        subject, _, obj = triple
        subject_found = entity_exists(subject, source_text)
        object_found = entity_exists(obj, source_text)
>>>>>>> Stashed changes
        if subject_found and object_found:
            valid.append(triple)
        else:
            rejected.append({
                "triple": triple,
                "subject_found": subject_found,
                "object_found": object_found
            })
    return {
        "valid": valid,
        "rejected": rejected
    }