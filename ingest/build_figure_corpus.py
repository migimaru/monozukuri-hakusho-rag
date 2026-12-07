"""図表の検索用データ（チャンク）を作る。

元にするもの
  curation/figures/C2a〜C2c_figures.jsonl   番号付きの図表180件（画像からの書き起こし）
  curation/figures/C2d_regions.jsonl        タイトルのない図表・コラムの図など53領域
  data/extracted/figures.jsonl            図表の資料・備考の行（PDFの文字データから）
  data/corpus/chunks.jsonl                本文のチャンク（図表に部・章・節の見出しを付けるのに使う）
  curation/crosscheck/X2_fixes.jsonl        照合で見つけた直し（書き起こしのファイルは書き換えず、ここで当てる）

やること
  - 1つの図表を1チャンクにする。タイトル・説明文・表（Markdown）・図の中の文字・単位と注記・資料を並べる
  - 次のページに続く図表（merged_into が付いたもの）は、続きの中身を親の図表のチャンクに足し、ページも足す
  - 長すぎる図表（表が長い）は、表の行で分け、どの部分にもタイトルと説明文と表の見出し行を付ける
  - 部・章・節・項・コラム名は、その図表に言及している本文チャンク（なければ同じページの本文チャンク）から写す

使い方: python ingest/build_figure_corpus.py   （先に ingest/build_corpus.py を実行しておく）
出力:   data/corpus/figure_chunks.jsonl
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "curation" / "figures"
CORPUS = ROOT / "data" / "corpus"
EXTRACTED = ROOT / "data" / "extracted"
FIXES = ROOT / "curation" / "crosscheck" / "X2_fixes.jsonl"

SOURCES = ("C2a_figures", "C2b_figures", "C2c_figures", "C2d_regions")
MAX_CHARS = 1800  # これを超える図表は、表の行で分ける
COPY_KEYS = ("part", "part_title", "chapter", "chapter_title", "section", "section_title", "item", "item_title",
             "sub_title", "column_title", "heading_path")


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fp:
        return [json.loads(line) for line in fp]


def find_home(rec: dict, pages: list[int], body: list[dict]) -> dict | None:
    """図表の見出しの元にする本文チャンク。本文で言及しているもの → 同じページのもの → 直前のページのもの。"""
    fid = rec["figure_id"]
    want_column = rec.get("region_kind") == "column_figure"
    mentions = [c for c in body if fid in c["figure_refs"] and set(c["pdf_pages"]) & set(pages)]
    if mentions:
        return mentions[0]
    same = [c for c in body if pages[0] in c["pdf_pages"]]
    if want_column and any(c["kind"] == "column" for c in same):
        same = [c for c in same if c["kind"] == "column"]
    if same:
        return same[0]
    before = [c for c in body if max(c["pdf_pages"]) < pages[0]]
    return before[-1] if before else None


def body_text(rec: dict, extra: list[dict], fig_meta: dict | None) -> tuple[str, list[str], list[str]]:
    """チャンクの頭（番号・タイトル・説明文）、末尾（図の中の文字・単位と注記・資料）、表の一覧。"""
    title = rec.get("title") or "（タイトルなし）"
    # 番号付きの図表は「図212-2 タイトル」、タイトルのない領域（p043-r1 など）はタイトルだけ
    head = [f"{rec['figure_id']} {title}" if not rec["figure_id"].startswith("p") else title]
    if rec.get("description"):
        head.append(rec["description"])
    tail = []
    for r in [rec] + extra:
        if r.get("text_in_figure"):
            tail.append(r["text_in_figure"])
    if rec.get("units_and_notes"):
        tail.append(rec["units_and_notes"])
    for e in extra:
        if e.get("units_and_notes") and e["units_and_notes"] != rec.get("units_and_notes"):
            tail.append(e["units_and_notes"])
    if fig_meta:
        for line in fig_meta.get("notes", []) + fig_meta.get("sources", []):
            if line not in "\n".join(tail):
                tail.append(line)
    tables = [r["data_markdown"] for r in [rec] + extra if r.get("data_markdown")]
    return "\n".join(head), tail, tables


def is_sep(line: str) -> bool:
    return line.startswith("|") and set(line.replace("|", "").strip()) <= set("-: ")


def split_table(table: str, budget: int) -> list[str]:
    """Markdownの表を行で分ける。分けた各部分に、小見出し（### …）と表の見出し行・区切り行を付ける。"""
    lines = table.splitlines()
    parts: list[str] = []
    section: list[str] = []  # ### の小見出し
    hdr: list[str] = []  # 表の見出し行と区切り行
    cur: list[str] = []

    def flush() -> None:
        if cur:
            parts.append("\n".join(section + hdr + cur))
            cur.clear()

    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            flush()
            section, hdr = [ln], []
        elif ln.startswith("|") and i + 1 < len(lines) and is_sep(lines[i + 1]):
            flush()
            hdr = [ln, lines[i + 1]]
            i += 1
        elif ln.strip():
            if cur and sum(len(x) + 1 for x in section + hdr + cur) + len(ln) > budget:
                flush()
            cur.append(ln)
        i += 1
    flush()
    return parts or [table]


def split_lines(text: str, budget: int) -> list[str]:
    """文章を行の区切りで、budget 字以内のかたまりに分ける。1行が長すぎるときは「。」で分ける。"""
    out: list[str] = []
    cur = ""
    for ln in text.splitlines():
        pieces = [ln] if len(ln) <= budget else [x for x in re.split(r"(?<=。)", ln) if x]
        for x in pieces:
            if cur and len(cur) + len(x) + 1 > budget:
                out.append(cur)
                cur = ""
            cur = cur + "\n" + x if cur else x
    if cur:
        out.append(cur)
    return out


def apply_fixes(records: list[dict]) -> int:
    """照合で見つけた直しを当てる。直す前の文字列が見つからなければ止める（書き起こしのファイルが変わった印）。"""
    if not FIXES.exists():
        return 0
    index = {(r["figure_id"], r["pdf_page"]): r for r in records}
    n = 0
    for fx in load_jsonl(FIXES):
        r = index[(fx["figure_id"], fx["pdf_page"])]
        if fx["old"] not in (r.get(fx["field"]) or ""):
            raise ValueError(f"直す前の文字列が見つからない: {fx['figure_id']} {fx['field']}")
        r[fx["field"]] = r[fx["field"]].replace(fx["old"], fx["new"])
        r["_fixed"] = True
        n += 1
    return n


def main() -> None:
    body = load_jsonl(CORPUS / "chunks.jsonl")
    printed = {p["pdf_page"]: (int(p["printed_page"]) if p["printed_page"] else None) for p in load_jsonl(EXTRACTED / "pages.jsonl")}
    meta = {(f["pdf_page"], f["figure_id"]): f for f in load_jsonl(EXTRACTED / "figures.jsonl")}

    records = []
    for name in SOURCES:
        for r in load_jsonl(FIGURES / f"{name}.jsonl"):
            r["_source"] = name
            records.append(r)
    n_fixed = apply_fixes(records)
    children: dict[str, list[dict]] = {}
    for r in records:
        if r.get("merged_into"):
            children.setdefault(r["merged_into"], []).append(r)

    out = []
    for r in records:
        if r.get("merged_into"):
            continue  # 親の図表に足す
        extra = [c for c in children.get(r["figure_id"], []) if c is not r]
        pages = sorted({r["pdf_page"]} | {c["pdf_page"] for c in extra})
        head, tail, tables = body_text(r, [c for c in extra if c["figure_id"] != r["figure_id"]],
                                       meta.get((r["pdf_page"], r["figure_id"])))
        tail_text = "\n".join(tail)
        table_text = "\n\n".join(tables)
        whole = "\n".join(x for x in (head, table_text, tail_text) if x)
        if len(whole) <= MAX_CHARS:
            pieces = [whole]
        else:
            # 頭（番号・タイトル・説明文）はどの部分にも付け、表は行で、図の中の文字などは行で分ける
            budget = max(400, MAX_CHARS - len(head))
            bodies = [part for t in tables for part in split_table(t, budget)] + split_lines(tail_text, budget)
            pieces = [f"{head}（{i}/{len(bodies)}）" + "\n" + b for i, b in enumerate(bodies, 1)]
        home = find_home(r, pages, body)
        for i, text in enumerate(pieces):
            c = {k: (home[k] if home else None) for k in COPY_KEYS}
            c.update({
                "chunk_id": None,
                "kind": "figure",
                "figure_id": r["figure_id"],
                "figure_type": r["figure_type"],
                "title": r["title"],
                "region_kind": r.get("region_kind"),
                "pdf_pages": pages,
                "printed_pages": [printed.get(p) for p in pages],
                "image": r["image"],
                "part_no": i + 1,
                "parts": len(pieces),
                "text": text,
                "n_chars": len(text),
                "review_status": r.get("human_review_status"),
                "fixed_by_crosscheck": r.get("_fixed", False),
                "source": r["_source"],
            })
            if home:
                c["heading_path"] = home["heading_path"]
            out.append(c)

    for i, c in enumerate(out, 1):
        c["chunk_id"] = f"f{i:04d}"
    with open(CORPUS / "figure_chunks.jsonl", "w", encoding="utf-8") as fp:
        for c in out:
            fp.write(json.dumps(c, ensure_ascii=False) + "\n")
    n_fig = len({(c["figure_id"], c["pdf_pages"][0]) for c in out})
    print(f"図表 {n_fig}件 → チャンク {len(out)}件（分けたもの {sum(1 for c in out if c['parts'] > 1 and c['part_no'] == 1)}件）、"
          f"続きを親に足したもの {sum(len(v) for v in children.values())}件、照合の直し {n_fixed}件、見出しが付かなかったもの {sum(1 for c in out if not c['heading_path'])}件")


if __name__ == "__main__":
    main()
