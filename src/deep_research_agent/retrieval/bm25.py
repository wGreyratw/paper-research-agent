"""BM25 关键词检索。

自己实现的原因：逻辑只有几十行，便于测试和解释，也不必多一个依赖。
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_@.][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be but by for from has have in is it its of on or that the their this to was were "
    "which with we our these those can will not also such than then there been into".split()
)


def tokenize(text: str) -> list[str]:
    """小写分词。连字符词同时保留整体和各部分，这样 Twitter-GMNER 和 GMNER 都能命中。"""
    tokens: list[str] = []
    for token in _TOKEN.findall(text.casefold()):
        token = token.strip(".")
        if not token or token in _STOPWORDS:
            continue
        tokens.append(token)
        if "-" in token or "_" in token:
            tokens.extend(part for part in re.split(r"[-_]", token) if part and part not in _STOPWORDS)
    return tokens


class BM25Index:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(tokenize(document)) for document in documents]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.average_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        document_frequency: Counter[str] = Counter()
        for counts in self.term_counts:
            document_frequency.update(counts.keys())
        total = len(documents)
        # 这个 IDF 公式保证非负，常见词不会产生负分
        self.idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        results = []
        for counts, length in zip(self.term_counts, self.lengths):
            normalization = self.k1 * (1 - self.b + self.b * length / self.average_length) if self.average_length else self.k1
            score = 0.0
            for term in terms:
                frequency = counts.get(term, 0)
                if frequency:
                    score += self.idf[term] * frequency * (self.k1 + 1) / (frequency + normalization)
            results.append(score)
        return results

    def search(self, query: str, top_k: int, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        """返回 (文档下标, 分数)。分数为 0 的文档没有命中任何查询词，不返回。"""
        ranked = [
            (index, score)
            for index, score in enumerate(self.scores(query))
            if score > 0 and (allowed is None or index in allowed)
        ]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:top_k]
