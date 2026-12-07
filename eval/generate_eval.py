"""回答の生成まで通して、評価の質問に答えさせ、機械的な目安で採点する。

採点（機械的な目安。最終の採点は人が回答を読んで確かめる）
  must_hit     必須の要点のうち、回答に入っているものの割合
               要点に数値があれば、その数値がすべて回答にあるか。数値がなければ、要点の主な語の6割以上が回答にあるか
  abstain_ok   範囲外の質問（expected=abstain）で「記載がない」と答えたか。答えるべき質問で、記載がないと逃げていないか
  cite_ok      箇条書きの行のうち、出典番号 [n] が付いている行の割合
  cite_gold    回答が挙げた出典に、根拠のページが入っているか（根拠のある質問だけ）
  unsupported  回答の数値（小数か％付き）のうち、渡した資料のどこにもないものの数（幻覚の疑い）

使い方: python eval/generate_eval.py --model qwen3:30b-a3b --think on [--method hybrid] [--k 8] [--set 調整用]
        [--bm25-extra 2]（method が vector_bm25 のとき）[--premise on]（問いの前提にも答えるルール）
        [--questions eval/questions_final2.jsonl]（質問のファイル。既定は eval/questions.jsonl）
        Strata（OpenAI互換、127.0.0.1:8080）は --model strata:qwen3.8-flash-next-q2_0
出力:   eval/results/gen_<model>_<think>_<method>.jsonl（1問1行、回答の全文つき）と、画面への表
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.answer import Answerer  # noqa: E402
from rag.embed import safe_name  # noqa: E402
from rag.llm import make_llm  # noqa: E402
from rag.search import Retriever  # noqa: E402
from rag.text import get_tokenizer  # noqa: E402

ABSTAIN_RE = re.compile(r"記載(が|は)(ありません|ない|されていません|見当たりません)|資料には(含まれて|書かれて)いません")
NUM_RE = re.compile(r"\d+(?:\.\d+)?(?=\s*(?:％|%|割|件|人|社|倍|兆|億|万|千|ポイント|pt|年))|\d+\.\d+")


def norm(t: str) -> str:
    return unicodedata.normalize("NFKC", t).replace(",", "")


def numbers(t: str) -> list[str]:
    return NUM_RE.findall(norm(t))


def must_hit(item: str, answer: str, tok) -> bool:
    a = norm(answer)
    nums = numbers(item)
    if nums:
        return all(n in a for n in nums)
    words = {w for w in tok(item) if len(w) >= 2}
    if not words:
        return False
    return sum(1 for w in words if w in a) / len(words) >= 0.6


def score(q: dict, ans, tok) -> dict:
    text = ans.text
    abstained = bool(ABSTAIN_RE.search(text)) and len(text) < 400
    bullets = [ln for ln in text.splitlines() if ln.lstrip().startswith(("-", "・", "*"))]
    cited_lines = [ln for ln in bullets if re.search(r"\[\d+\]", ln)]
    gold = {e["pdf_page"] for e in q["evidence"]}
    cited_pages = {p for n in ans.cited if 1 <= n <= len(ans.chunks) for p in ans.chunks[n - 1]["pdf_pages"]}
    ctx = norm("\n".join(c["text"] for c in ans.chunks))
    unsupported = sorted({n for n in numbers(text) if n not in ctx and not re.fullmatch(r"(19|20)\d\d", n)})
    row = {
        "abstained": abstained,
        "abstain_ok": abstained if q["expected"] == "abstain" else not abstained,
        "cite_ok": len(cited_lines) / len(bullets) if bullets else (1.0 if ans.cited else 0.0),
        "cite_gold": bool(cited_pages & gold) if gold else None,
        "unsupported": unsupported,
    }
    if q["expected"] == "answer":
        hits = [must_hit(m, text, tok) for m in q["must"]]
        row["must_each"] = hits
        row["must_hit"] = sum(hits) / len(hits)
    else:
        row["must_hit"] = None
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="モデル名（strata:… でStrata）。--profile と どちらかを指定")
    ap.add_argument("--profile", help="config.json の LLM の設定名（strata / qwen36 / qwen36-fast）")
    ap.add_argument("--think", choices=("on", "off"), default="off")
    ap.add_argument("--method", default="vector")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--set", default="調整用")
    ap.add_argument("--tag", default="", help="出力ファイル名に付ける印（指示文の版など）")
    ap.add_argument("--bm25-extra", type=int, default=0, help="vector_bm25 で、ベクトルの上位に足す BM25 の件数")
    ap.add_argument("--premise", choices=("on", "off"), default="off", help="問いの前提にも答えるルールを指示文に足す")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(ROOT / args.questions, encoding="utf-8")]
    qs = [q for q in qs if q["set"] == args.set]
    retriever = Retriever()
    if args.profile:
        from rag.config import llm_from_profile, load_config

        prof = load_config()["llm_profiles"][args.profile]
        llm = llm_from_profile(prof)
        args.model, args.think = prof["model"], "on" if prof.get("think") else "off"
    else:
        llm = make_llm(args.model, think=args.think == "on")
    # 画面と同じ組み立て（Answerer.from_config）で作る
    answerer = Answerer.from_config(retriever, llm, {"search_method": args.method, "top_k": args.k,
                                                     "bm25_extra": args.bm25_extra, "cover_premise": args.premise == "on"})
    tok = get_tokenizer("sudachi_c")

    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 印がないときは、既定と違う設定を名前に入れ、別の設定の結果を上書きしないようにする
    if args.tag:
        tag = f"_{args.tag}"
    else:
        tag = (f"_k{args.k}" if args.k != 8 else "") + (f"_bm{args.bm25_extra}" if args.bm25_extra else "")
        tag += "_premise" if args.premise == "on" else ""
    out = out_dir / f"gen_{safe_name(args.model)}_think-{args.think}_{args.method}{tag}.jsonl"
    rows = []
    with open(out, "w", encoding="utf-8") as fp:
        for q in qs:
            ans = answerer.answer(q["question"])
            s = ans.stats
            row = {
                "id": q["id"], "question": q["question"], "expected": q["expected"],
                "answer": ans.text, "cited": ans.cited, "sources": [x["label"] for x in ans.sources()],
                "chunks": [c["chunk_id"] for c in ans.chunks],
                "search_sec": round(ans.search_sec, 2), "first_token_sec": s.first_token_sec and round(s.first_token_sec, 1),
                "total_sec": s.total_sec and round(s.total_sec, 1), "tokens_per_sec": s.tokens_per_sec and round(s.tokens_per_sec, 1),
                "eval_tokens": s.eval_tokens, "prompt_tokens": s.prompt_tokens,
                **score(q, ans, tok),
            }
            rows.append(row)
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            fp.flush()
            print(f"{q['id']} 要点={row['must_hit'] if row['must_hit'] is not None else '-'} 保留OK={row['abstain_ok']} "
                  f"出典={row['cite_ok']:.2f} 根拠を出典に={row['cite_gold']} 資料にない数値={row['unsupported']} "
                  f"最初の文字={row['first_token_sec']}秒 全体={row['total_sec']}秒", flush=True)

    ans_rows = [r for r in rows if r["must_hit"] is not None]
    summary = {
        "model": args.model, "think": args.think, "method": args.method, "k": args.k, "set": args.set, "tag": args.tag,
        "bm25_extra": args.bm25_extra, "premise": args.premise, "questions": args.questions,
        "must_hit": statistics.mean(r["must_hit"] for r in ans_rows),
        "abstain_ok": statistics.mean(r["abstain_ok"] for r in rows),
        "cite_ok": statistics.mean(r["cite_ok"] for r in rows),
        "cite_gold": statistics.mean(r["cite_gold"] for r in rows if r["cite_gold"] is not None),
        "unsupported_total": sum(len(r["unsupported"]) for r in rows),
        "first_token_sec_median": statistics.median(r["first_token_sec"] or 0 for r in rows),
        "total_sec_median": statistics.median(r["total_sec"] or 0 for r in rows),
        "tokens_per_sec_median": statistics.median(r["tokens_per_sec"] or 0 for r in rows),
    }
    out.with_name(out.stem + "_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
