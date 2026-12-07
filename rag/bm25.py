"""BM25（キーワードの一致で探す方式）。外部のライブラリを使わずに書く。"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Callable


class BM25:
    def __init__(self, docs: list[str], tokenizer: Callable[[str], list[str]], k1: float = 1.2, b: float = 0.75):
        self.tokenizer = tokenizer
        self.k1, self.b = k1, b
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)  # 語 → [(文書番号, 出現回数)]
        for i, d in enumerate(docs):
            tf = Counter(tokenizer(d))
            self.doc_len.append(sum(tf.values()))
            for term, n in tf.items():
                self.postings[term].append((i, n))
        self.n_docs = len(docs)
        self.avg_len = sum(self.doc_len) / max(1, self.n_docs)
        # 出てくる文書が少ない語ほど重い。負にならない形（BM25+ 等で使われる +1）にする
        self.idf = {
            t: math.log(1 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()
        }

    def scores(self, query: str) -> list[float]:
        out = [0.0] * self.n_docs
        for term, qn in Counter(self.tokenizer(query)).items():
            if term not in self.postings:
                continue
            idf = self.idf[term]
            for i, n in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                out[i] += idf * n * (self.k1 + 1) / (n + norm)
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        order = sorted(range(self.n_docs), key=lambda i: -s[i])[:k]
        return [(i, s[i]) for i in order if s[i] > 0]
