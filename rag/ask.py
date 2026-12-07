"""端末から1つの質問に答える（画面を使わない動作確認用）。

使い方:
  python -m rag.ask "DXに手を付けていない会社は、何が理由で進んでいないの？"
  set RAG_LLM=qwen36 & python -m rag.ask "…"     （Ollama の qwen3.6 版で答える）
"""

from __future__ import annotations

import sys

from rag.answer import Answer, Answerer
from rag.config import load_config, make_llm_from_config
from rag.search import Retriever


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    question = " ".join(sys.argv[1:])
    cfg = load_config()
    retriever = Retriever(tokenizer=cfg["tokenizer"], embed_model=cfg["embed_model"])
    answerer = Answerer.from_config(retriever, make_llm_from_config(cfg), cfg)
    print(f"［{cfg['llm_profiles'][cfg['llm']]['label']}／検索：{cfg['search_method']}］\n")
    ans = Answer(question=question)
    for piece in answerer.stream(question, ans):
        print(piece, end="", flush=True)
    print("\n\n出典")
    for s in ans.sources():
        print(f"  [{s['n']}] {s['label']}")
    st = ans.stats
    print(f"\n（検索 {ans.search_sec:.1f}秒、最初の文字まで {st.first_token_sec or 0:.1f}秒、全体 {st.total_sec or 0:.1f}秒）")


if __name__ == "__main__":
    main()
