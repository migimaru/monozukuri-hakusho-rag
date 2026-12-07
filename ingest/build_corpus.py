"""本文の検索用データ（チャンク）を作る。

やること
  1. 目次（PDF 5〜9ページ）から部・章・節・項の一覧を読み取る
  2. 本文のページを順に読み、見出しから「いまどの部・章・節・項か」を追いかける
  3. コラム（「コラム」の見出しから、本文の11ptの文字や次の見出しが出るまで）を本文と分けて扱う
  4. 段落にまとめ、見出しの区切りと文字数で検索の単位（チャンク）に分ける
  5. 本文の見出しが目次と合っているかを確かめる

図表の中の文字（figure_text など）は使わない。図表は画像からの書き起こし（curation/figures/ の C2）から別に検索用データを作る。

出力
  data/corpus/chunks.jsonl         1チャンク1行
  data/corpus/toc.json             目次から読み取った見出し
  data/corpus/corpus_summary.json  件数・文字数と、目次との照合結果

使い方: python ingest/build_corpus.py   （先に ingest/extract_pdf.py を実行しておく）
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXTRACTED = ROOT / "data" / "extracted"
# 検索から外すページ（表紙・目次・部の扉など）。PDFから自動では決められないため、手で決めて固定している
EXCLUDED_PAGES = ROOT / "ingest" / "excluded_pages.json"
OUT = ROOT / "data" / "corpus"

TOC_PAGES = range(5, 10)
PART2_FIRST_PAGE = 257  # 第2部の最初の本文ページ（256は第2部の扉）
PART_TITLES = {1: "ものづくり基盤技術の現状と課題", 2: "令和5年度においてものづくり基盤技術の振興に関して講じた施策"}

# チャンクの長さ（文字数）。段落の途中では切らず、長すぎる段落だけ文の区切りで分ける
MIN_TEXT_SIZE = 9.5  # これより小さい文字は図解の中の文字として使わない
CHUNK_MIN = 250
CHUNK_MAX = 700

ZEN = str.maketrans("０１２３４５６７８９．", "0123456789.")
CHAPTER_RE = re.compile(r"^第\s*(\d+)\s*章$")
SECTION_RE = re.compile(r"^第\s*(\d+)\s*節\s*(.+)$")
ITEM_RE = re.compile(r"^(\d+)[．.]\s*(.+)$")
SUB_RE = re.compile(r"^（(\d+)）\s*(.+)$")
FIG_REF_RE = re.compile(r"(図|表)\s?(\d{3}-\d+)((?:[・、]\d+)*)")
FOOTNOTE_RE = re.compile(r"^\d+\s")
CAPTION_LIKE_RE = re.compile(r"^(出所|資料|写真|備考|注\d*|（注\d*）)[：:]")
COLUMN_META_RE = re.compile(r"\s*(所在地|従業員数|資本金)\s*：.*$")


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fp:
        return [json.loads(line) for line in fp]


def norm(text: str) -> str:
    return text.translate(ZEN)


# ---------------------------------------------------------------- 目次


def parse_toc(pages: dict[int, dict]) -> list[dict]:
    """目次の行を、字下げの位置から 部・章・節・項 に分ける。末尾の数字は印刷ページ。"""
    entries: list[dict] = []
    for n in TOC_PAGES:
        for l in pages[n]["lines"]:
            text = l["text"].strip()
            x0, size = l["bbox"][0], l["size"]
            if text in ("目 次", "目次"):
                continue
            m = re.match(r"^(.*?)\s*(\d+)$", norm(text))
            title, page = (m.group(1).strip(), int(m.group(2))) if m else (norm(text), None)
            if size >= 17:
                level = "part"
            elif x0 < 80:
                level = "chapter"
            elif x0 < 100:
                level = "section"
            elif x0 < 125:
                level = "item"
            else:  # 前の行の続き（見出しが2行にわたる）
                if entries:
                    prev = entries[-1]
                    prev["title"] = (prev["title"] + title).strip()
                    if page is not None and prev["printed_page"] is None:
                        prev["printed_page"] = page
                continue
            if level == "part" and entries and entries[-1]["level"] == "part" and not re.match(r"^第\d+部", title):
                entries[-1]["title"] += title  # 部の見出しが2行にわたる
                continue
            entries.append({"level": level, "title": title, "printed_page": page})
    # 「第1章 業況」→ 番号と見出しに分ける
    for e in entries:
        m = re.match(r"^第(\d+)(部|章|節)\s*(.*)$", e["title"])
        if m:
            e["number"], e["title"] = int(m.group(1)), m.group(3).strip()
        else:
            m = ITEM_RE.match(e["title"])
            if m:
                e["number"], e["title"] = int(m.group(1)), m.group(2).strip()
    return entries


# ---------------------------------------------------------------- 本文を読む


class State:
    def __init__(self) -> None:
        self.part = None
        self.chapter = None  # (番号, 見出し)
        self.section = None
        self.item = None
        self.sub = None
        self.column = None  # コラムの見出し（コラムの中にいるとき）
        self.column_no = 0
        self.awaiting_column_title = False

    def path(self) -> dict:
        return {
            "part": self.part,
            "chapter": self.chapter,
            "section": self.section,
            "item": self.item,
            "sub": self.sub,
            "column": self.column,
        }


def is_column_title_line(l: dict) -> bool:
    return l["role"] == "heading" and l["size"] >= 12 and ("Bold" in l["font"] or "Medium" in l["font"])


def read_paragraphs(pages: list[dict], excluded: set[int]) -> tuple[list[dict], dict[int, list[str]], list[dict]]:
    """本文を段落の列にする。段落ごとに、その時点の部・章・節・項とコラムかどうかを持たせる。"""
    st = State()
    paras: list[dict] = []
    footnotes: dict[int, list[str]] = {}
    headings_seen: list[dict] = []
    cur: dict | None = None

    def close() -> None:
        nonlocal cur
        if cur and cur["text"].strip():
            paras.append(cur)
        cur = None

    def start(kind: str, l: dict, page: int, text: str) -> None:
        nonlocal cur
        close()
        cur = {
            "kind": kind,  # body / heading / note
            "is_column": st.column is not None,
            "path": st.path(),
            "column_no": st.column_no if st.column else None,
            "pages": [page],
            "size": l["size"],
            "last_x0": l["bbox"][0],
            "text": text,
        }

    last_heading: dict | None = None  # 2行目が続くかもしれない章・節・項の見出し

    for p in pages:
        n = p["pdf_page"]
        if n in excluded or n < 15:
            continue
        st.part = 2 if n >= PART2_FIRST_PAGE else 1
        in_footnote = False
        chapter_title_on_page = None
        for l in p["lines"]:
            if l["role"] not in ("body", "heading") or l["size"] < MIN_TEXT_SIZE:
                continue  # 9.5pt未満の見出しは、コラムの図や図解の中の文字
            text = l["text"].strip()
            ntext = norm(text)
            x0, y0, size = l["bbox"][0], l["bbox"][1], l["size"]

            # 見出しの2行目（同じ書体・大きさで、番号がなく、1行目より右から始まる）
            if last_heading is not None:
                lh = last_heading
                if (
                    l["role"] == "heading" and l["font"] == lh["font"] and l["size"] == lh["size"]
                    and x0 > lh["x0"] + 5 and y0 - lh["y0"] < 30
                    and not (ITEM_RE.match(ntext) or SUB_RE.match(ntext) or SECTION_RE.match(ntext))
                ):
                    extend_heading(st, lh["level"], text, headings_seen, cur)
                    lh["y0"] = y0
                    continue
                last_heading = None

            # 巻末の参考文献
            if l["role"] == "heading" and text == "参考文献" and size >= 16:
                close()
                st.chapter = (None, "参考文献")
                st.section = st.item = st.sub = st.column = None
                continue

            # ページ下の脚注（10.5ptで「1 …」から始まる行と、その続き）
            if size == 10.5 and (in_footnote or (y0 > 600 and FOOTNOTE_RE.match(ntext))):
                in_footnote = True
                footnotes.setdefault(n, []).append(text)
                continue

            if l["role"] == "heading":
                # 章の扉：章の名前（16pt）と「第 N 章」
                if size == 16 and "Maru" in l["font"]:
                    chapter_title_on_page = text
                    continue
                m = CHAPTER_RE.match(ntext)
                if m and size >= 16:
                    close()
                    st.chapter = (int(m.group(1)), chapter_title_on_page)
                    st.section = st.item = st.sub = st.column = None
                    headings_seen.append({"level": "chapter", "number": int(m.group(1)), "title": chapter_title_on_page, "pdf_page": n})
                    continue
                m = SECTION_RE.match(ntext)
                if m and size >= 14:
                    close()
                    st.section = (int(m.group(1)), m.group(2).strip())
                    st.item = st.sub = st.column = None
                    headings_seen.append({"level": "section", "number": int(m.group(1)), "title": m.group(2).strip(), "pdf_page": n})
                    last_heading = {"level": "section", "font": l["font"], "size": size, "x0": x0, "y0": y0}
                    continue
                if text == "コラム":
                    close()
                    st.column_no += 1
                    st.column = ""
                    st.awaiting_column_title = True
                    continue
                if st.awaiting_column_title and is_column_title_line(l):
                    st.column = (st.column + COLUMN_META_RE.sub("", text)).strip()
                    continue
                m = ITEM_RE.match(ntext)
                if m and size == 12 and x0 < 80:
                    close()
                    st.item = (int(m.group(1)), m.group(2).strip())
                    st.sub = st.column = None
                    st.awaiting_column_title = False
                    headings_seen.append({"level": "item", "number": int(m.group(1)), "title": m.group(2).strip(), "pdf_page": n})
                    start("heading", l, n, text)
                    last_heading = {"level": "item", "font": l["font"], "size": size, "x0": x0, "y0": y0}
                    continue
                m = SUB_RE.match(ntext)
                if m and size == 11 and x0 < 70:
                    close()
                    st.sub = (int(m.group(1)), m.group(2).strip())
                    st.column = None
                    st.awaiting_column_title = False
                    start("heading", l, n, text)
                    last_heading = {"level": "sub", "font": l["font"], "size": size, "x0": x0, "y0": y0}
                    continue

            # 本文の11ptの文字が出たら、コラムは終わり
            if st.column is not None and size == 11 and l["role"] == "body":
                close()
                st.column = None
            if st.awaiting_column_title and not is_column_title_line(l):
                st.awaiting_column_title = False

            if l["role"] == "heading":
                # 小見出し（コラムの中の見出し、①②、＜要件＞など）は1段落として置く
                start("heading", l, n, text)
                continue

            # 段落の切れ目：字下げ（前の行より右から始まる。または前の行が「。」で終わり、字下げの位置から始まる）、
            # 文字の大きさが変わる、出所・写真などの注記
            new_para = (
                cur is None
                or cur["kind"] != "body"
                or abs(cur["size"] - size) > 0.1
                or x0 >= cur["last_x0"] + 7
                or (cur["text"].endswith("。") and (x0 - indent_base(size)) >= 7)
                or CAPTION_LIKE_RE.match(ntext) is not None
                or (cur["is_column"] != (st.column is not None))
            )
            if size == 10.5 and not CAPTION_LIKE_RE.match(ntext) and cur and cur["kind"] == "note":
                new_para = False  # 注記の2行目
            if new_para:
                start("note" if size == 10.5 else "body", l, n, text)
            else:
                if n not in cur["pages"]:
                    cur["pages"].append(n)
                cur["text"] += join_sep(cur["text"], text) + text
                cur["last_x0"] = x0
    close()
    return paras, footnotes, headings_seen


def extend_heading(st: State, level: str, text: str, seen: list[dict], cur: dict | None) -> None:
    """2行にわたる見出しの2行目を、いまの節・項・小見出しの名前と、見出しの段落につなげる。"""
    if level == "section":
        st.section = (st.section[0], st.section[1] + text)
    elif level == "item":
        st.item = (st.item[0], st.item[1] + text)
    elif level == "sub":
        st.sub = (st.sub[0], st.sub[1] + text)
    if level in ("section", "item") and seen:
        seen[-1]["title"] += text
    if cur is not None and cur["kind"] == "heading":
        cur["text"] += text
        cur["path"] = st.path()


_INDENT_BASE = {11.0: 71.0, 10.0: 76.0, 10.5: 71.0}


def indent_base(size: float) -> float:
    return _INDENT_BASE.get(size, 71.0)


def join_sep(prev: str, nxt: str) -> str:
    """行をつなぐ。英数字どうしが行をまたぐときだけ空白を入れる。"""
    if prev and nxt and re.match(r"[A-Za-z0-9]", prev[-1]) and re.match(r"[A-Za-z]", nxt[0]):
        return " "
    return ""


# ---------------------------------------------------------------- チャンクに分ける


def split_long(text: str, limit: int) -> list[str]:
    """長すぎる段落を「。」の区切りで分ける。"""
    sents = re.split(r"(?<=。)", text)
    out, buf = [], ""
    for s in sents:
        if buf and len(buf) + len(s) > limit:
            out.append(buf)
            buf = ""
        buf += s
    if buf:
        out.append(buf)
    return out


def unit_key(par: dict) -> tuple:
    p = par["path"]
    return (p["part"], p["chapter"], p["section"], p["item"], par["column_no"] if par["is_column"] else None)


def fmt(t) -> str | None:
    return None if t is None else (t[1] if isinstance(t, tuple) else t)


def heading_path(path: dict, printed: dict[int, int | None]) -> str:
    parts = [f"第{path['part']}部"]
    if path["chapter"] and path["chapter"][0] is None:
        parts.append(path["chapter"][1])
    elif path["chapter"]:
        parts.append(f"第{path['chapter'][0]}章 {path['chapter'][1] or ''}".strip())
    if path["section"]:
        parts.append(f"第{path['section'][0]}節 {path['section'][1]}")
    if path["item"]:
        parts.append(f"{path['item'][0]}．{path['item'][1]}")
    if path["sub"]:
        parts.append(f"（{path['sub'][0]}）{path['sub'][1]}")
    if path["column"] is not None:
        parts.append(f"コラム「{path['column']}」")
    return " > ".join(parts)


def make_chunks(paras: list[dict], footnotes: dict[int, list[str]], printed: dict[int, int | None]) -> list[dict]:
    chunks: list[dict] = []
    buf: list[dict] = []

    def flush() -> None:
        if not buf:
            return
        text = "\n".join(b["text"] for b in buf).strip()
        if not text:
            buf.clear()
            return
        pages = sorted({pg for b in buf for pg in b["pages"]})
        first = buf[0]
        path = dict(first["path"])
        # チャンクの中で一番最後に出た小見出しではなく、最初の段落の位置を代表にする
        is_ref = path["chapter"] is not None and path["chapter"][0] is None
        chunks.append({
            "chunk_id": None,
            "kind": "column" if first["is_column"] else ("reference" if is_ref else "body"),
            "part": path["part"],
            "part_title": PART_TITLES[path["part"]],
            "chapter": path["chapter"][0] if path["chapter"] else None,
            "chapter_title": path["chapter"][1] if path["chapter"] else None,
            "section": path["section"][0] if path["section"] else None,
            "section_title": fmt(path["section"]),
            "item": path["item"][0] if path["item"] else None,
            "item_title": fmt(path["item"]),
            "sub_title": fmt(path["sub"]),
            "column_title": path["column"],
            "heading_path": heading_path(path, printed),
            "pdf_pages": pages,
            "printed_pages": [printed.get(pg) for pg in pages],
            "figure_refs": figure_refs(text),
            "text": text,
            "n_chars": len(text),
        })
        buf.clear()

    prev_key = None
    for par in paras:
        key = unit_key(par)
        size_now = sum(len(b["text"]) for b in buf)
        if key != prev_key:
            flush()
        elif par["kind"] == "heading" and size_now >= CHUNK_MIN:
            flush()  # 小見出しの前で区切る
        elif size_now + len(par["text"]) > CHUNK_MAX and size_now >= CHUNK_MIN:
            flush()
        prev_key = key
        if len(par["text"]) > CHUNK_MAX:
            for piece in split_long(par["text"], CHUNK_MAX):
                if sum(len(b["text"]) for b in buf) + len(piece) > CHUNK_MAX and buf:
                    flush()
                buf.append({**par, "text": piece})
        else:
            buf.append(par)
    flush()

    # 短すぎるチャンク（見出しだけ、コラム末尾の写真の説明だけ等）は、同じ単位の前後のチャンクにつなぐ
    def join(a: dict, b: dict) -> dict:
        c = {**a, "text": a["text"] + "\n" + b["text"], "pdf_pages": sorted(set(a["pdf_pages"] + b["pdf_pages"]))}
        c["printed_pages"] = [printed.get(pg) for pg in c["pdf_pages"]]
        c["figure_refs"] = figure_refs(c["text"])
        c["n_chars"] = len(c["text"])
        return c

    SHORT = 80
    merged: list[dict] = []
    for c in chunks:
        if merged and merged[-1]["n_chars"] < SHORT and same_unit(merged[-1], c):
            c = {**join(merged.pop(), c), **{k: c[k] for k in ("sub_title",) if c[k]}}
        elif merged and c["n_chars"] < SHORT and same_unit(merged[-1], c):
            c = join(merged.pop(), c)
        merged.append(c)

    # 脚注は、そのページを含む最後のチャンクの末尾に付ける
    last_chunk_of_page: dict[int, int] = {}
    for i, c in enumerate(merged):
        for pg in c["pdf_pages"]:
            last_chunk_of_page[pg] = i
    for pg, notes in footnotes.items():
        if pg in last_chunk_of_page:
            c = merged[last_chunk_of_page[pg]]
            c["footnotes"] = c.get("footnotes", []) + [" ".join(notes)]

    prefix = {"body": "b", "column": "c", "reference": "r"}
    for i, c in enumerate(merged, 1):
        c["chunk_id"] = f"{prefix[c['kind']]}{i:04d}"
        c.setdefault("footnotes", [])
    return merged


def same_unit(a: dict, b: dict) -> bool:
    keys = ("part", "chapter", "section", "item", "kind", "column_title")
    return all(a[k] == b[k] for k in keys)


def figure_refs(text: str) -> list[str]:
    """本文が言及している図表番号。「図432-4・5」は 図432-4 と 図432-5 にする。"""
    out = []
    for kind, base, rest in FIG_REF_RE.findall(norm(text)):
        out.append(f"{kind}{base}")
        head = base.split("-")[0]
        for extra in re.findall(r"\d+", rest):
            out.append(f"{kind}{head}-{extra}")
    return sorted(set(out), key=out.index)


# ---------------------------------------------------------------- 目次との照合


def check_against_toc(toc: list[dict], seen: list[dict], printed: dict[int, int | None]) -> dict:
    """本文で見つけた章・節・項が、目次と同じ見出し・同じページかを確かめる。"""

    def key(t: str) -> str:
        return re.sub(r"[\s　]", "", norm(t or ""))

    toc_body = [e for e in toc if e["level"] in ("chapter", "section", "item") and e["title"] != "参考資料"]
    toc_keys = Counter((e["level"], key(e["title"])) for e in toc_body)
    seen_keys = Counter((s["level"], key(s["title"])) for s in seen)
    # 同じ見出し（「まとめ」「資金繰り対策」など）が何度も出るので、出てくる順に対応させてページを比べる
    page_mismatch = []
    toc_seq = [(e["level"], key(e["title"]), e["printed_page"]) for e in toc_body]
    seen_seq = [(s["level"], key(s["title"]), s) for s in seen]
    j = 0
    for lv, t, pg in toc_seq:
        while j < len(seen_seq) and (seen_seq[j][0], seen_seq[j][1]) != (lv, t):
            j += 1
        if j == len(seen_seq):
            break
        s = seen_seq[j][2]
        got = printed.get(s["pdf_page"])
        if pg is not None and (got is None or int(got) != pg):
            page_mismatch.append({**s, "printed_page": got, "toc_page": pg})
        j += 1
    return {
        "toc_entries": len(toc_body),
        "found_in_body": len(seen),
        "in_toc_not_found": [f"{lv}:{t}" for (lv, t) in (toc_keys - seen_keys)],
        "found_not_in_toc": [f"{lv}:{t}" for (lv, t) in (seen_keys - toc_keys)],
        "page_mismatch": page_mismatch,
    }


def main() -> None:
    pages_list = load_jsonl(EXTRACTED / "pages.jsonl")
    pages = {p["pdf_page"]: p for p in pages_list}
    printed = {p["pdf_page"]: (int(p["printed_page"]) if p["printed_page"] else None) for p in pages_list}
    excluded = {int(k) for k in json.loads(EXCLUDED_PAGES.read_text(encoding="utf-8"))["pages"]}

    toc = parse_toc(pages)
    paras, footnotes, seen = read_paragraphs(pages_list, excluded)
    chunks = make_chunks(paras, footnotes, printed)
    check = check_against_toc(toc, seen, printed)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "chunks.jsonl", "w", encoding="utf-8") as fp:
        for c in chunks:
            fp.write(json.dumps(c, ensure_ascii=False) + "\n")
    (OUT / "toc.json").write_text(json.dumps(toc, ensure_ascii=False, indent=2), encoding="utf-8")

    lens = [c["n_chars"] for c in chunks]
    covered = {pg for c in chunks for pg in c["pdf_pages"]}
    in_scope = {n for n in pages if n not in excluded and n >= 15}
    summary = {
        "chunks": len(chunks),
        "by_kind": dict(Counter(c["kind"] for c in chunks)),
        "columns": len({(c["column_title"], c["chapter"]) for c in chunks if c["kind"] == "column"}),
        "chars_total": sum(lens),
        "chars_median": statistics.median(lens),
        "chars_min": min(lens),
        "chars_max": max(lens),
        "pages_in_scope": len(in_scope),
        "pages_without_body_chunk": sorted(in_scope - covered),
        "chunks_without_chapter": sum(1 for c in chunks if c["chapter"] is None),
        "toc_check": check,
    }
    (OUT / "corpus_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "toc_check"}, ensure_ascii=False, indent=2))
    print("目次との照合:", json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in check.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
