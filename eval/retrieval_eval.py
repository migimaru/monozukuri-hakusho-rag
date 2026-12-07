"""検索の3方式を、評価の質問の「根拠のページ」が上位に来るかで比べる。

既定は調整用の質問（T01〜T08）。--set で誤答の分析用（set 欄は「最終確認用」、F01〜F12）なども測れる。
ページの一致は、本文と図表のどちらのチャンクでも当たりとする。図表の一致は図表番号で別に測る（figure_recall@10）。

指標
  first_rank   根拠のページを含むチャンクが最初に出た順位（10位までに出なければ None）
  hit@5, hit@10  5位・10位までに根拠のページが1つでも出たか
  page_recall@10  根拠のページのうち、10位までに出たページの割合
  figure_recall@10  根拠の図表番号のうち、その図表のチャンクが10位までに出た割合（根拠に図表がある質問だけ）

使い方: python eval/retrieval_eval.py [--set 調整用] [--questions eval/questions.jsonl] [--tokenizer sudachi_c] [--embed qwen3-embedding:8b-q8_0]
出力:   eval/results/retrieval_<tokenizer>_<embed>.json（誤答の分析用（set 欄は「最終確認用」）は末尾に _analysis）と、画面への表
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.embed import safe_name  # noqa: E402
from rag.search import Retriever  # noqa: E402

METHODS = ("bm25", "vector", "hybrid")
K = 10


def load_questions(set_name: str, path: str = "eval/questions.jsonl") -> list[dict]:
    with open(ROOT / path, encoding="utf-8") as fp:
        qs = [json.loads(line) for line in fp]
    return [q for q in qs if q["set"] == set_name]


def evaluate(r: Retriever, q: dict, method: str) -> dict:
    gold = {e["pdf_page"] for e in q["evidence"]}
    hits = r.search(q["question"], method, K)
    first = next((h.rank for h in hits if gold & set(h.chunk["pdf_pages"])), None)
    found = {pg for h in hits for pg in h.chunk["pdf_pages"]} & gold
    gold_figs = {e["figure_id"] for e in q["evidence"] if e.get("figure_id")}
    found_figs = {h.chunk.get("figure_id") for h in hits} & gold_figs
    return {
        "figure_recall@10": len(found_figs) / len(gold_figs) if gold_figs else None,
        "first_rank": first,
        "hit@5": first is not None and first <= 5,
        "hit@10": first is not None,
        "page_recall@10": len(found) / len(gold) if gold else None,
        "top": [{"rank": h.rank, "chunk_id": h.chunk["chunk_id"], "pdf_pages": h.chunk["pdf_pages"]} for h in hits],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="調整用")
    ap.add_argument("--tokenizer", default="sudachi_c")
    ap.add_argument("--embed", default="qwen3-embedding:8b-q8_0")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--tag", default="", help="出力ファイル名の末尾に付ける印")
    args = ap.parse_args()

    r = Retriever(tokenizer=args.tokenizer, embed_model=args.embed)
    qs = [q for q in load_questions(args.set, args.questions) if q["evidence"]]  # 範囲外の質問（根拠なし）は検索では測らない
    rows = []
    for q in qs:
        row = {"id": q["id"], "question": q["question"], "gold_pages": sorted({e["pdf_page"] for e in q["evidence"]})}
        for m in METHODS:
            row[m] = evaluate(r, q, m)
        rows.append(row)

    summary = {}
    for m in METHODS:
        res = [row[m] for row in rows]
        summary[m] = {
            "hit@5": sum(x["hit@5"] for x in res) / len(res),
            "hit@10": sum(x["hit@10"] for x in res) / len(res),
            "page_recall@10": sum(x["page_recall@10"] for x in res) / len(res),
            "mrr@10": sum(1 / x["first_rank"] for x in res if x["first_rank"]) / len(res),
        }
        figs = [x["figure_recall@10"] for x in res if x["figure_recall@10"] is not None]
        summary[m]["figure_recall@10"] = sum(figs) / len(figs) if figs else None

    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.set == "調整用" else "_analysis" if args.set == "最終確認用" else f"_{args.set}"
    tag = f"_{args.tag}" if args.tag else ""
    out = out_dir / f"retrieval_{args.tokenizer}_{safe_name(args.embed)}{suffix}{tag}.json"
    out.write_text(
        json.dumps({"set": args.set, "tokenizer": args.tokenizer, "embed": args.embed, "summary": summary, "rows": rows},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"質問 {len(rows)}問（{args.set}）  分かち書き={args.tokenizer}  埋め込み={args.embed}")
    print("質問  根拠のページ        " + "  ".join(f"{m:>7}" for m in METHODS) + "   （根拠が最初に出た順位）")
    for row in rows:
        ranks = "  ".join(f"{str(row[m]['first_rank'] or '-'):>7}" for m in METHODS)
        print(f"{row['id']}   {str(row['gold_pages']):<18} {ranks}")
    for key in ("hit@5", "hit@10", "page_recall@10", "figure_recall@10", "mrr@10"):
        print(f"{key:<15}" + "  ".join(f"{summary[m][key]:>7.2f}" for m in METHODS))
    print(f"保存: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
