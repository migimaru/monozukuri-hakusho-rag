"""検索のための文字の正規化と分かち書き。"""

from __future__ import annotations

import re
import unicodedata

# ひらがな・カタカナ・漢字の連なり／英数字の連なり
_JA_RUN = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿々〆ヵヶー]+")
_ASCII_RUN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def normalize(text: str) -> str:
    """全角英数字を半角に、「⼤」のような部首の字を通常の漢字にそろえる（NFKC）。小文字にする。"""
    return unicodedata.normalize("NFKC", text).lower()


def tokenize_bigram(text: str) -> list[str]:
    """日本語は2文字ずつ（1文字だけの語はその1文字）、英数字は語ごとに区切る。辞書を使わない。"""
    t = normalize(text)
    tokens: list[str] = []
    for m in re.finditer(f"{_JA_RUN.pattern}|{_ASCII_RUN.pattern}", t):
        run = m.group(0)
        if _ASCII_RUN.fullmatch(run):
            tokens.append(run)
        elif len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


TOKENIZERS = {"bigram": tokenize_bigram}


def get_tokenizer(name: str):
    if name.startswith("sudachi"):  # sudachi_a / sudachi_c。SudachiPyを入れてあるときだけ使う
        from rag import text_sudachi

        return getattr(text_sudachi, f"tokenize_{name}")
    return TOKENIZERS[name]
