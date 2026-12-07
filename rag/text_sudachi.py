"""SudachiPy（辞書を使う日本語の分かち書き）による、BM25用の語の切り出し。

- 分割の単位：A（短い単位。「中小企業」→「中小」「企業」）と C（長い単位。「中小企業」のまま）を選べる
- 表記ゆれをそろえるため、Sudachiの正規化形を使う（「ディジタル」→「デジタル」、「出来る」→「できる」など）
- 意味の薄い語（助詞・助動詞・記号と、「する」「ある」「こと」などの語）は捨てる
"""

from __future__ import annotations

from functools import lru_cache

from sudachipy import dictionary, tokenizer

from rag.text import normalize

KEEP_POS = {"名詞", "動詞", "形容詞", "形状詞", "接尾辞", "接頭辞", "副詞"}
# 正規化形で比べるため、「いる」→「居る」のような形も入れておく
STOP = {"する", "為る", "ある", "有る", "いる", "居る", "なる", "成る", "こと", "事", "もの", "物", "よう", "様", "ため", "為",
        "の", "れる", "られる", "できる", "出来る", "等", "的", "化"}
MODES = {"a": tokenizer.Tokenizer.SplitMode.A, "c": tokenizer.Tokenizer.SplitMode.C}


@lru_cache(maxsize=1)
def _tok():
    return dictionary.Dictionary(dict="core").create()


def tokenize_sudachi(text: str, mode: str = "a") -> list[str]:
    out = []
    # Sudachiは一度に約49KBまでしか受け付けないため、行ごとに渡す
    for line in normalize(text).splitlines():
        if not line.strip():
            continue
        for m in _tok().tokenize(line, MODES[mode]):
            if m.part_of_speech()[0] not in KEEP_POS:
                continue
            w = m.normalized_form().lower()
            if w in STOP or not w.strip():
                continue
            out.append(w)
    return out


def tokenize_sudachi_a(text: str) -> list[str]:
    return tokenize_sudachi(text, "a")


def tokenize_sudachi_c(text: str) -> list[str]:
    return tokenize_sudachi(text, "c")
