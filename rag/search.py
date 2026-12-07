"""検索：BM25（キーワード）、ベクトル（意味の近さ）、ハイブリッド（2つの順位を合わせる）、
ベクトル＋BM25補足（ベクトルの上位k件に、BM25の上位のうちまだ入っていないものを bm25_extra 件足す）。

ベクトル＋BM25補足は、ベクトルでは上位に来ないが固有名詞（企業名など）で拾えるチャンクを補うためのもの。
ベクトルの上位k件はそのまま残すので、ベクトルだけのときに渡していた資料は減らない。

ハイブリッドは Reciprocal Rank Fusion（RRF）で合わせる。点数の尺度が違う2方式を、
順位だけで公平に混ぜられるため。score = Σ 1 / (rrf_k + 順位)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag.bm25 import BM25
from rag.embed import OllamaEmbedder, load_or_build
from rag.text import get_tokenizer

ROOT = Path(__file__).resolve().parent.parent
CORPUS_FILES = (
    ROOT / "data" / "corpus" / "chunks.jsonl",  # 本文・コラム・参考文献（ingest/build_corpus.py）
    ROOT / "data" / "corpus" / "figure_chunks.jsonl",  # 図表の書き起こし（ingest/build_figure_corpus.py）
)
INDEX_DIR = ROOT / "data" / "index"


def load_chunks(paths: tuple[Path, ...] = CORPUS_FILES) -> list[dict]:
    out = []
    for path in paths:
        if path.exists():
            with open(path, encoding="utf-8") as fp:
                out.extend(json.loads(line) for line in fp)
    return out


def index_text(c: dict) -> str:
    """検索に使う文章。見出し（どの章・節・コラムか）を本文の前に付ける。"""
    return f"{c['heading_path']}\n{c['text']}"


@dataclass
class Hit:
    chunk: dict
    score: float
    rank: int
    method: str


class Retriever:
    def __init__(
        self,
        chunks: list[dict] | None = None,
        tokenizer: str = "sudachi_c",
        embed_model: str | None = "qwen3-embedding:8b-q8_0",
        rrf_k: int = 60,
        pool: int = 50,
    ):
        self.chunks = chunks if chunks is not None else load_chunks()
        texts = [index_text(c) for c in self.chunks]
        self.bm25 = BM25(texts, get_tokenizer(tokenizer))
        self.tokenizer_name = tokenizer
        self.embedder = OllamaEmbedder(embed_model) if embed_model else None
        self.vecs = (
            load_or_build(self.embedder, [c["chunk_id"] for c in self.chunks], texts, INDEX_DIR) if self.embedder else None
        )
        self.rrf_k, self.pool = rrf_k, pool

    def _bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        return self.bm25.search(query, k)

    def _vector(self, query: str, k: int) -> list[tuple[int, float]]:
        q = self.embedder.embed_query(query)
        sims = self.vecs @ q
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]

    def search(self, query: str, method: str = "hybrid", k: int = 10, bm25_extra: int = 0) -> list[Hit]:
        """method が vector_bm25 のときだけ bm25_extra を使い、返す件数は k + bm25_extra になる。"""
        if bm25_extra < 0:
            raise ValueError(f"bm25_extra は0以上: {bm25_extra}")
        if method == "bm25":
            ranked = self._bm25(query, k)
        elif method == "vector":
            ranked = self._vector(query, k)
        elif method == "hybrid":
            fused: dict[int, float] = {}
            for lst in (self._bm25(query, self.pool), self._vector(query, self.pool)):
                for r, (i, _) in enumerate(lst, 1):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + r)
            ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
        elif method == "vector_bm25":
            ranked = self._vector(query, k)
            taken = {i for i, _ in ranked}
            extra = [(i, s) for i, s in self._bm25(query, max(self.pool, k + bm25_extra)) if i not in taken][:bm25_extra]
            ranked = ranked + extra
        else:
            raise ValueError(method)
        return [Hit(self.chunks[i], s, r, method) for r, (i, s) in enumerate(ranked, 1)]
