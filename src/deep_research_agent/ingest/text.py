"""文本规范化、断行合并和分句。"""

from __future__ import annotations

import re
import unicodedata

SOFT_HYPHEN = "­"
_HYPHENATED_WORD = re.compile(r"([^\W\d_]+)-([^\W\d_]+)")
_TRAILING_WORD = re.compile(r"([^\W\d_]+)-$")
_LEADING_WORD = re.compile(r"^([^\W\d_]+)")

# 这些缩写后面的句点不是句子结尾
_ABBREVIATIONS = {
    "al", "e.g", "i.e", "fig", "figs", "eq", "eqs", "ref", "refs", "vs", "cf",
    "etc", "sec", "no", "nos", "pp", "vol", "dr", "mr", "ms", "prof", "tab",
}
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9(\[\"'])")


def normalize_line(text: str) -> str:
    """统一 Unicode 写法和空白，保留行尾软连字符供合并时判断。"""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def collapse_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace(SOFT_HYPHEN, "")).strip()


def build_vocabulary(lines: list[str]) -> tuple[set[str], set[str]]:
    """统计全文中行内出现的连字符词和普通词，用来判断断行连字符是否该保留。"""
    hyphenated: set[str] = set()
    plain: set[str] = set()
    for line in lines:
        for left, right in _HYPHENATED_WORD.findall(line):
            hyphenated.add(f"{left}-{right}".casefold())
        plain.update(word.casefold() for word in re.findall(r"[^\W\d_]+", line))
    return hyphenated, plain


def join_lines(lines: list[str], vocabulary: tuple[set[str], set[str]] | None = None) -> str:
    """合并同一段的多行，处理断行连字符。

    - 软连字符一定是排版断词，直接拼接。
    - `incorpo-` + `rating` 这类断词去掉连字符。
    - `cross-` + `modal` 如果全文其他地方写作 cross-modal，则保留。
    - `Twitter-` + `GMNER` 下一行不是小写时保留连字符，也不加空格。
    """
    hyphenated, plain = vocabulary or (set(), set())
    result = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if not result:
            result = line
        elif result.endswith(SOFT_HYPHEN):
            result = result[:-1] + line
        elif result.endswith("-"):
            result = _join_hyphenated(result, line, hyphenated, plain)
        else:
            result = f"{result} {line}"
    return collapse_spaces(result)


def _join_hyphenated(left: str, right: str, hyphenated: set[str], plain: set[str]) -> str:
    trailing = _TRAILING_WORD.search(left)
    leading = _LEADING_WORD.search(right)
    if not trailing or not leading or not right[0].islower():
        return left + right
    head, tail = trailing.group(1), leading.group(1)
    with_hyphen = f"{head}-{tail}".casefold()
    without_hyphen = f"{head}{tail}".casefold()
    if with_hyphen in hyphenated and without_hyphen not in plain:
        return left + right
    return left[:-1] + right


def split_sentences(text: str) -> list[str]:
    """按句切分，避开 et al.、Fig. 这类缩写和数字中的句点。"""
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        candidate = text[start : match.start()].rstrip()
        last_token = candidate.rsplit(" ", 1)[-1].rstrip(".").lstrip("([").casefold()
        if last_token in _ABBREVIATIONS or (len(last_token) == 1 and last_token.isalpha()):
            continue
        sentences.append(text[start : match.end()].strip())
        start = match.end()
    remainder = text[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences


def strip_heading_number(text: str) -> str:
    return re.sub(r"^\s*(?:\d+(?:\.\d+)*\.?|\d+\)|[A-Z]\.|[IVXL]+\.)\s+", "", text)


def normalize_heading(text: str) -> str:
    """用于匹配标题：去掉编号、大小写和符号。"""
    return re.sub(r"[\W_]+", "", strip_heading_number(normalize_line(text))).casefold()


def digit_ratio(text: str) -> float:
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return 0.0
    return sum(character.isdigit() for character in compact) / len(compact)


def ends_sentence(text: str) -> bool:
    return bool(re.search(r"[.!?:;][\"')\]]*$", text.rstrip()))
