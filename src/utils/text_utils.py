import re
from collections import Counter


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\u3000", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_paragraphs(text: str) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []
    paragraphs = re.split(r"\n{2,}|\n(?=\S)", normalized)
    cleaned = [paragraph.strip() for paragraph in paragraphs if paragraph.strip()]
    return cleaned


def keyword_counter(text: str, keywords: list[str]) -> Counter:
    counter: Counter = Counter()
    if not text:
        return counter
    for keyword in keywords:
        count = text.count(keyword)
        if count:
            counter[keyword] = count
    return counter


def contains_effective_keyword(text: str, keywords: list[str]) -> bool:
    return bool(keyword_counter(text, keywords))


def is_false_positive(paragraph: str, ignore_patterns: list[str], min_length: int = 20) -> bool:
    if len(paragraph) < min_length:
        return True
    lowered = paragraph.lower()
    if re.fullmatch(r"[0-9A-Za-z.\-()（）/ ]+", paragraph):
        return True
    return any(pattern.lower() in lowered for pattern in ignore_patterns)


def keyword_share(text: str, keywords: list[str]) -> float:
    text = normalize_text(text)
    if not text:
        return 0.0
    hits = sum(keyword_counter(text, keywords).values())
    return hits / max(len(text), 1)
