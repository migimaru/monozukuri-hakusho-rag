"""1つの質問に答える：検索 → 資料を渡して回答を書かせる → 回答に付いた出典番号を資料と結びつける。"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from rag.llm import GenStats, OllamaChat
from rag.prompt import build_messages, source_label
from rag.search import Retriever

CITE_RE = re.compile(r"\[(\d+)\]")
EMPTY_SECTION_RE = re.compile(r"\n*^##[^\n]*\n*(?:(?:なし|該当なし|（なし）|-\s*なし)[。]?\s*)?(?=^##|\Z)", re.M)


def clean_answer(text: str) -> str:
    """中身のない見出しを除く。
    - 「## 事例」のあとに何もない、または「なし」だけのもの
    - 2つ目以降の見出し（事例など）で、出典番号が1つもないもの（「資料に事例はありません」のような断り書き）"""
    text = EMPTY_SECTION_RE.sub("", text.strip()).strip()
    sections = [s for s in re.split(r"(?m)^(?=## )", text) if s.strip()]
    # 最初の見出し（要点）は、出典番号がなくても残す（「記載がありません」と答える場合など）
    keep = [s for i, s in enumerate(sections) if i == 0 or not s.startswith("## ") or CITE_RE.search(s)]
    return "".join(keep).strip()


@dataclass
class Answer:
    question: str
    text: str = ""
    chunks: list[dict] = field(default_factory=list)  # 渡した資料（番号順）
    cited: list[int] = field(default_factory=list)  # 回答が出典に挙げた番号
    method: str = ""
    search_sec: float = 0.0
    stats: GenStats | None = None

    def sources(self) -> list[dict]:
        """回答が挙げた出典（画面の出典カード用）。"""
        out = []
        for n in self.cited:
            if 1 <= n <= len(self.chunks):
                c = self.chunks[n - 1]
                out.append({"n": n, "label": source_label(c), "chunk_id": c["chunk_id"], "pdf_pages": c["pdf_pages"],
                            "figure_id": c.get("figure_id"), "image": c.get("image")})
        return out


def cited_numbers(text: str) -> list[int]:
    seen: list[int] = []
    for m in CITE_RE.finditer(text):
        n = int(m.group(1))
        if n not in seen:
            seen.append(n)
    return seen


class Answerer:
    def __init__(self, retriever: Retriever, llm: OllamaChat, method: str = "hybrid", k: int = 8,
                 bm25_extra: int = 0, cover_premise: bool = False):
        self.retriever, self.llm, self.method, self.k = retriever, llm, method, k
        self.bm25_extra, self.cover_premise = bm25_extra, cover_premise

    @classmethod
    def from_config(cls, retriever: Retriever, llm, cfg: dict, method: str | None = None, k: int | None = None):
        """config.json の検索と指示文の設定で作る（画面・端末・評価で同じ組み立てを使う）。"""
        return cls(retriever, llm, method or cfg["search_method"], k or cfg["top_k"],
                   bm25_extra=cfg.get("bm25_extra", 0), cover_premise=cfg.get("cover_premise", False))

    def stream(self, question: str, ans: Answer) -> Iterator[str]:
        t0 = time.perf_counter()
        hits = self.retriever.search(question, self.method, self.k, self.bm25_extra)
        ans.search_sec = time.perf_counter() - t0
        ans.chunks = [h.chunk for h in hits]
        ans.method = self.method
        ans.stats = GenStats(model=self.llm.model)
        for piece in self.llm.stream(build_messages(question, ans.chunks, self.cover_premise), ans.stats):
            ans.text += piece
            yield piece
        ans.text = clean_answer(ans.text)
        ans.cited = cited_numbers(ans.text)

    def answer(self, question: str) -> Answer:
        ans = Answer(question=question)
        for _ in self.stream(question, ans):
            pass
        return ans
