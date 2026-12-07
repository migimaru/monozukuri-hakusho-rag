"""LLMに渡す資料（検索の上位）に、根拠のページがどれだけ入るかを設定ごとに比べる。

retrieval_eval.py は「根拠が何位に出たか」を見る。こちらは、実際にLLMに渡す件数の中に
根拠のページがすべて入ったか（根拠が複数ページにまたがる質問で、2つ目を拾えたか）を見る。

指標
  page_recall   根拠のページのうち、渡す資料に入ったページの割合（質問ごとの平均）
  all_pages     根拠のページがすべて渡す資料に入った質問の割合
  fig_recall    根拠の図表のうち、その図表のチャンクが渡す資料に入った割合（根拠に図表がある質問だけ）

使い方: python eval/context_eval.py [--set 調整用] [--questions eval/questions.jsonl]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.search import Retriever  # noqa: E402

# (表示名, 検索方式, 件数k, BM25で足す件数)
CONFIGS = [
    ("ベクトル 8件", "vector", 8, 0),
    ("ベクトル 10件", "vector", 10, 0),
    ("ベクトル 12件", "vector", 12, 0),
    ("ベクトル 8件＋BM25 2件", "vector_bm25", 8, 2),
    ("ベクトル 8件＋BM25 4件", "vector_bm25", 8, 4),
    ("ベクトル 10件＋BM25 2件", "vector_bm25", 10, 2),
    ("ハイブリッド 8件", "hybrid", 8, 0),
    ("ハイブリッド 12件", "hybrid", 12, 0),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="調整用")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    args = ap.parse_args()
    qs = [json.loads(l) for l in open(ROOT / args.questions, encoding="utf-8")]
    qs = [q for q in qs if q["set"] == args.set and q["evidence"]]
    r = Retriever()
    rows, summary = [], {}
    for name, method, k, extra in CONFIGS:
        rec, alls, figs, per = [], [], [], {}
        for q in qs:
            gold = {e["pdf_page"] for e in q["evidence"]}
            hits = r.search(q["question"], method, k, extra)
            pages = {p for h in hits for p in h.chunk["pdf_pages"]}
            rec.append(len(gold & pages) / len(gold))
            alls.append(gold <= pages)
            gf = {e["figure_id"] for e in q["evidence"] if e.get("figure_id")}
            if gf:
                figs.append(len(gf & {h.chunk.get("figure_id") for h in hits}) / len(gf))
            per[q["id"]] = f"{len(gold & pages)}/{len(gold)}"
        summary[name] = {"page_recall": sum(rec) / len(rec), "all_pages": sum(alls) / len(alls),
                         "fig_recall": sum(figs) / len(figs) if figs else None, "per_question": per}
    out = ROOT / "eval" / "results" / f"context_{Path(args.questions).stem}_{args.set}.json"
    out.write_text(json.dumps({"set": args.set, "questions": args.questions, "summary": summary}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"{args.set} 根拠のある{len(qs)}問")
    print(f"{'設定':<22} ページ  全ページ  図表   質問ごと（拾えた根拠ページ/根拠ページ）")
    for name, s in summary.items():
        fr = f"{s['fig_recall']:.0%}" if s["fig_recall"] is not None else "-"
        print(f"{name:<22} {s['page_recall']:>5.0%} {s['all_pages']:>7.0%} {fr:>6}   " + " ".join(f"{k}:{v}" for k, v in s["per_question"].items()))
    print(f"保存: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
