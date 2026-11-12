"""不调用 LLM 的硬校验。

只能拦住确定有问题的情况，看不懂语义，所以通过硬校验不代表结论正确。
数字和否定只在引用及其相邻句中比较：同一个 chunk 其他位置碰巧出现的数字不算证据。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from ..ingest.text import split_sentences

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—−"), "-")
_QUOTES = {ord("‘"): "'", ord("’"): "'", ord("“"): '"', ord("”"): '"'}
# 排除 F1、Twitter2015 这种和字母连写的情况，Stage-1、Twitter-2015 这种名称的一部分，以及 paper_001 这种 ID
_NUMBER = re.compile(r"(?<![A-Za-z0-9._])(?<![A-Za-z]-)\d+(?:\.\d+)?(?![A-Za-z0-9])")
_NEGATIONS = frozenset(
    "not no never without none cannot neither nor fails fail failed lack lacks lacking unable".split()
)


@dataclass(frozen=True)
class HardCheckFailure:
    reason: str


def normalize_for_match(text: str) -> str:
    """统一 Unicode、连字符、引号和空白。模型抄写时这些差异不算改动原文。"""
    text = unicodedata.normalize("NFKC", text).replace("­", "")
    text = text.translate(_DASHES).translate(_QUOTES)
    return re.sub(r"\s+", " ", text).strip()


def quote_in_text(quote: str, text: str) -> bool:
    needle = normalize_for_match(quote).lower()
    return bool(needle) and needle in normalize_for_match(text).lower()


def build_evidence_context(quote: str, text: str, neighbors: int = 1) -> str:
    """返回引用所在的句子及前后相邻句，给硬校验和判定模型使用。"""
    normalized = normalize_for_match(text)
    start = normalized.lower().find(normalize_for_match(quote).lower())
    if start < 0:
        return normalized
    end = start + len(normalize_for_match(quote))

    position = 0
    spans = []
    for sentence in split_sentences(normalized):
        begin = normalized.find(sentence, position)
        spans.append((begin, begin + len(sentence)))
        position = begin + len(sentence)
    touched = [index for index, (begin, stop) in enumerate(spans) if begin < end and start < stop]
    if not touched:
        return normalized
    first = max(touched[0] - neighbors, 0)
    last = min(touched[-1] + neighbors, len(spans) - 1)
    return normalized[spans[first][0] : spans[last][1]]


def extract_numbers(text: str) -> set[str]:
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", normalize_for_match(text))
    return {_canonical_number(match) for match in _NUMBER.findall(cleaned)}


def _canonical_number(number: str) -> str:
    return number.rstrip("0").rstrip(".") if "." in number else number


def check_numbers(claim: str, evidence: str) -> HardCheckFailure | None:
    missing = extract_numbers(claim) - extract_numbers(evidence)
    if missing:
        return HardCheckFailure(f"Numbers in the claim do not appear in the evidence: {sorted(missing)}.")
    return None


def _has_negation(text: str) -> bool:
    lowered = normalize_for_match(text).lower()
    return bool(_NEGATIONS & set(re.findall(r"[a-z]+", lowered))) or "n't" in lowered


def check_negation(claim: str, evidence: str) -> HardCheckFailure | None:
    if _has_negation(claim) and not _has_negation(evidence):
        return HardCheckFailure("The claim contains a negation, but the evidence does not.")
    return None


def run_hard_checks(claim: str, quote: str, text: str) -> HardCheckFailure | None:
    if not quote_in_text(quote, text):
        return HardCheckFailure("The quote does not appear in the cited chunks.")
    context = build_evidence_context(quote, text)
    return check_numbers(claim, context) or check_negation(claim, context)
