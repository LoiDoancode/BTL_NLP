"""
Triplet Parser: strip chat template / special tokens về chuẩn danh sách (Subject, Predicate, Object).
Owner: Bùi Thị Bích Phượng (24021601)
"""

import re
from typing import TypeAlias
Triple: TypeAlias = tuple[str, str, str]

<<<<<<< Updated upstream
def clean_text(text: str) -> str:
    """Xóa các ký tự đặc biệt, khoảng trắng thừa, và chuẩn hóa văn bản."""
    special_tokens = [
        "[BOS]", "[EOS]",  "[PAD]",
        "<bos>", "<eos>", "<pad>",
        "<|im_start|>", "<|im_end|>"
    ]

    for token in special_tokens:
        text = text.replace(token, "")

=======
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_SPECIAL_TOKEN_RE = re.compile(
    r"<\|(?:im_start|start_header_id)\|>\s*"
    r"(?:system|developer|user|assistant|tool)?"
    r"(?:\s*<\|end_header_id\|>)?"
    r"|<\|(?:channel|meta_sep|meta_start)\|>\s*"
    r"(?:analysis|final|commentary|justify|confidence|summary|complete|notification|delegate_summary|juicepred)\b"
    r"|<\|[^|]+\|>"
    r"|\[(?:BOS|EOS|PAD)\]|</?(?:bos|eos|pad|s)>",
    flags=re.IGNORECASE,
)


def strip_special_tokens(text: str) -> str:
    """Strip Qwen/ChatML, Llama, and common tokenizer markers without joining lines."""
    text = _THINK_BLOCK_RE.sub("", text)
    return _SPECIAL_TOKEN_RE.sub("", text)


def clean_text(text: str) -> str:
    """Xóa khối <think>, các special token của LLM/Scratch và chuẩn hóa khoảng trắng."""
    text = strip_special_tokens(text)
>>>>>>> Stashed changes
    return re.sub(r"\s+", " ", text).strip()

def parse_triplet(text: str) -> list[Triple]:
    """Chuyển đổi văn bản thành danh sách các triplet (Subject, Predicate, Object)."""
    if not isinstance(text, str) or not text.strip():
        return[]
    text = clean_text(text)
    triples=[]
    candidates = re.findall(r"\(([^()]*)\)", text)
    for candidate in candidates:
        parts = candidate.split("|")
        if len(parts) != 3:
            continue
        subject, predicate, obj = [part.strip() for part in parts]
        if not subject or not predicate or not obj:
            continue
        triples.append((subject, predicate, obj))
    return triples

def normalize_triple(triple: Triple) -> Triple:
    """Chuẩn hóa các thành phần của triplet."""
    return tuple(
        re.sub(r"\s+", " ", part).strip().casefold()
        for part in triple
    )

def deduplicate_triples(triples: list[Triple]) -> list[Triple]:
    """Loại bỏ các triplet trùng lặp."""
    result = []
    seen = set()
    for triple in triples:
        normalized = normalize_triple(triple)
        if normalized not in seen:
            seen.add(normalized)
            result.append(triple)
    return result
