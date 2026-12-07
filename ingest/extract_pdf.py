"""白書のPDFから、行ごとの文字と位置を取り出し、本文と図表を分ける。

出力
  data/extracted/pages.jsonl    1ページ1行。各行の文字・位置・役割（本文、見出し、図表の中の文字など）
  data/extracted/figures.jsonl  図表1件1行。図表番号、タイトル、範囲、備考、資料（出典）

役割の判定（白書の組版を調べて決めた規則）
  - 柱（ページ上部の章名）、つめ（右端の縦書きの節名）、ノンブル（ページ番号）は本文から外す
  - 図表のタイトルは「UDShinMGoPr6-Regular・12pt」で「図/表 + 番号」から始まる行
  - 図表の範囲は、タイトルの行から、その下の「資料：」の段落の終わりまで
    （「資料：」がなければ、次の図表のタイトルの手前か、図表の線の下端まで）
  - 範囲の中の行は、タイトル・備考・資料を除き「図表の中の文字」として本文と分ける

使い方: python ingest/extract_pdf.py
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT / "document.pdf"
OUT_DIR = ROOT / "data" / "extracted"

# ページの飾り（柱・つめ・ノンブル）の位置。A4（595×842pt）の白書の組版から決めた
HEADER_BOTTOM = 70.0  # これより上は柱
FOOTER_TOP = 785.0  # これより下の線・枠はノンブルまわりの飾りとみなす（文字には使わない）
PAGE_NO_TOP, PAGE_NO_BOTTOM = 788.0, 800.0  # ノンブル（印刷ページ番号）の文字がある高さ
PAGE_NO_LEFT, PAGE_NO_RIGHT = 60.0, 530.0  # ノンブルは左端か右端にある
CONTENT_BOTTOM = 820.0  # 本文や図表の注記はこの高さまで入ることがある
ROMAN = set("IVX")
TAB_LEFT = 565.0  # これより右はつめ（節名の縦書き）

CAPTION_FONT = "UDShinMGoPr6-Regular"
CAPTION_SIZE = 12.0
CAPTION_RE = re.compile(r"^(図|表)\s?([0-9０-９]+[-－‐][0-9０-９]+)\s*(.*)$")
NOTE_RE = re.compile(r"^(資料|出所|備考|注\d*|（注\d*）)[：:]")
SOURCE_LABELS = ("資料", "出所")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f]")  # PDFに混ざる制御文字（BELなど）
BODY_FONTS = ("ShinMGoPr6N-Regular",)
CONTINUATION_INDENT = 90.0  # 「資料：」「備考：」の2行目以降はこの位置より右から始まる（「備考： 1．」の「2．」は x=91.9）


@dataclass
class Line:
    text: str
    x0: float
    top: float
    x1: float
    bottom: float
    font: str
    size: float
    role: str = "other"
    figure_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "bbox": [round(self.x0, 1), round(self.top, 1), round(self.x1, 1), round(self.bottom, 1)],
            "font": self.font,
            "size": self.size,
            "role": self.role,
            "figure_id": self.figure_id,
        }


@dataclass
class Figure:
    figure_id: str  # 例: 図232-6
    kind: str  # 図 / 表
    title: str
    pdf_page: int
    x0: float
    top: float
    x1: float
    bottom: float
    notes: list[str] = field(default_factory=list)  # 備考・注
    sources: list[str] = field(default_factory=list)  # 資料
    end_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "figure_id": self.figure_id,
            "kind": self.kind,
            "title": self.title,
            "pdf_page": self.pdf_page,
            "bbox": [round(self.x0, 1), round(self.top, 1), round(self.x1, 1), round(self.bottom, 1)],
            "notes": self.notes,
            "sources": self.sources,
            "end_reason": self.end_reason,
        }


def to_halfwidth_digits(s: str) -> str:
    return s.translate(str.maketrans("０１２３４５６７８９－‐", "0123456789--"))


def font_name(char: dict) -> str:
    return char["fontname"].split("+")[-1]


def is_page_number_char(obj: dict) -> bool:
    return (
        obj.get("object_type") == "char"
        and PAGE_NO_TOP <= obj["top"] <= PAGE_NO_BOTTOM
        and (obj["x0"] < PAGE_NO_LEFT or obj["x0"] > PAGE_NO_RIGHT)
        and (obj["text"].isdigit() or obj["text"] in ROMAN)
    )


def is_furniture(obj: dict) -> bool:
    """柱・つめ・ノンブル。文字は、ページ下でもノンブル以外は本文として残す
    （ページの最下行の本文や、図表の資料の行が785pt付近より下に来るページがある）。"""
    if obj["top"] < HEADER_BOTTOM or obj["x0"] >= TAB_LEFT:
        return True
    if obj.get("object_type") == "char":
        return is_page_number_char(obj)
    return obj["top"] > FOOTER_TOP


def make_lines(page) -> list[Line]:
    raw = page.extract_text_lines(return_chars=True, strip=True)
    lines = []
    for r in raw:
        chars = [c for c in r["chars"] if c["text"].strip()]
        if not chars or not r["text"].strip():
            continue
        # 行の書体と大きさは、最初の文字（箇条書きの記号のことがある）ではなく、最も多い文字で決める
        counts: dict[tuple[str, float], int] = {}
        for c in chars:
            key = (font_name(c), round(c["size"], 1))
            counts[key] = counts.get(key, 0) + 1
        font, size = max(counts, key=counts.get)
        text = CONTROL_RE.sub("", r["text"]).strip()
        if not text:
            continue
        lines.append(
            Line(
                text=text,
                x0=r["x0"],
                top=r["top"],
                x1=r["x1"],
                bottom=r["bottom"],
                font=font,
                size=size,
            )
        )
    lines.sort(key=lambda l: (round(l.top), l.x0))
    return lines


def furniture_text(page) -> tuple[str, str | None]:
    """柱の文字と、印刷されたページ番号を返す。"""
    header = page.filter(lambda o: o.get("object_type") != "char" or o["top"] < HEADER_BOTTOM)
    header_text = " ".join((header.extract_text() or "").split())
    digits = "".join(c["text"] for c in sorted(page.chars, key=lambda c: c["x0"]) if is_page_number_char(c) and c["text"].isdigit())
    return header_text, (digits or None)


def graphics_bottom(page, top: float, limit: float) -> float | None:
    """top から limit までの間にある線・枠・画像の下端。"""
    objs = page.rects + page.lines + page.curves + page.images
    bottoms = [o["bottom"] for o in objs if o["top"] >= top - 2 and o["bottom"] <= limit + 2 and not is_furniture(o)]
    return max(bottoms) if bottoms else None


def is_paragraph_line(l: Line) -> bool:
    """本文の段落の行らしいか（本文の書体・大きさで、左端から始まる長い行）。"""
    return l.font in BODY_FONTS and l.size >= 10.5 and l.x0 < 90 and len(l.text) >= 30 and not NOTE_RE.match(l.text)


def find_figures(page, pdf_page: int, lines: list[Line]) -> list[Figure]:
    captions = []
    for i, l in enumerate(lines):
        m = CAPTION_RE.match(l.text)
        if m and l.font == CAPTION_FONT and abs(l.size - CAPTION_SIZE) < 0.3:
            captions.append((i, m))

    figures = []
    for n, (i, m) in enumerate(captions):
        cap = lines[i]
        cap.role = "caption"
        fig_id = f"{m.group(1)}{to_halfwidth_digits(m.group(2))}"
        next_cap_top = lines[captions[n + 1][0]].top if n + 1 < len(captions) else CONTENT_BOTTOM
        fig = Figure(fig_id, m.group(1), m.group(3).strip(), pdf_page, cap.x0, cap.top, cap.x1, cap.bottom)

        # タイトルの下で、最初に現れる「資料：」の段落の終わりを範囲の下端にする
        end = None
        j = i + 1
        while j < len(lines) and lines[j].top < next_cap_top:
            nm = NOTE_RE.match(lines[j].text)
            if nm and lines[j].font in BODY_FONTS:
                block = [lines[j]]
                k = j + 1
                while (
                    k < len(lines)
                    and lines[k].x0 >= CONTINUATION_INDENT
                    and lines[k].top - block[-1].bottom < 10
                    and not NOTE_RE.match(lines[k].text)
                ):
                    block.append(lines[k])
                    k += 1
                text = "".join(b.text for b in block)
                for b in block:
                    b.role = "figure_source" if nm.group(1) in SOURCE_LABELS else "figure_note"
                    b.figure_id = fig_id
                (fig.sources if nm.group(1) in SOURCE_LABELS else fig.notes).append(text)
                end = block[-1].bottom
                if nm.group(1) in SOURCE_LABELS:
                    fig.end_reason = "source"
                    break
                j = k
                continue
            j += 1

        if end is None or not fig.sources:
            # 「資料：」がない図表は、線の下端か、図表の後に始まる本文の段落の手前までにする
            para_top = next(
                (
                    l.top
                    for l in lines[i + 1 :]
                    if l.top < next_cap_top and is_paragraph_line(l) and (end is None or l.top > end)
                ),
                next_cap_top,
            )
            g = graphics_bottom(page, cap.top, para_top)
            candidates = [v for v in (end, g) if v is not None]
            end = max(candidates) if candidates else cap.bottom
            fig.end_reason = "graphics" if g is not None else "caption_only"
        fig.bottom = end
        figures.append(fig)

    # 横に並んだ図表（タイトルの高さがほぼ同じ）は、左右で範囲を分ける
    for a in figures:
        for b in figures:
            if a is not b and abs(a.top - b.top) < 20 and a.x0 < b.x0:
                mid = (a.x1 + b.x0) / 2
                a.x1, b.x0 = mid, mid
    for f in figures:
        if not any(f is not o and abs(f.top - o.top) < 20 for o in figures):
            f.x0, f.x1 = 60.0, TAB_LEFT - 5
    return figures


def assign_roles(lines: list[Line], figures: list[Figure]) -> None:
    for l in lines:
        if l.role != "other":
            continue
        cy = (l.top + l.bottom) / 2
        cx = (l.x0 + l.x1) / 2
        inside = [f for f in figures if f.top <= cy <= f.bottom and f.x0 <= cx <= f.x1]
        if inside:
            l.role = "figure_text"
            l.figure_id = inside[0].figure_id
        elif "Medium" in l.font or "Bold" in l.font or "DeBold" in l.font or l.size >= 12:
            l.role = "heading"
        elif l.size >= 9.5:
            l.role = "body"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(PDF_PATH.read_bytes()).hexdigest()
    pages_out, figs_out = [], []
    with pdfplumber.open(PDF_PATH) as pdf:
        for pdf_page, page in enumerate(pdf.pages, 1):
            page = page.dedupe_chars()  # 太字を重ね打ちで表した文字（「55..88」など）を1文字にする
            header_text, printed = furniture_text(page)
            body = page.filter(lambda o: o.get("object_type") != "char" or not is_furniture(o))
            lines = make_lines(body)
            figures = find_figures(body, pdf_page, lines)
            assign_roles(lines, figures)
            pages_out.append(
                {
                    "pdf_page": pdf_page,
                    "printed_page": printed,
                    "running_header": header_text,
                    "n_images": len(page.images),
                    "image_bboxes": [
                        [round(i["x0"], 1), round(i["top"], 1), round(i["x1"], 1), round(i["bottom"], 1)]
                        for i in page.images
                    ],
                    "lines": [l.to_dict() for l in lines],
                }
            )
            figs_out.extend(f.to_dict() for f in figures)
            if pdf_page % 50 == 0:
                print(f"{pdf_page}ページまで処理")

    with open(OUT_DIR / "pages.jsonl", "w", encoding="utf-8") as fp:
        for p in pages_out:
            fp.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "figures.jsonl", "w", encoding="utf-8") as fp:
        for f in figs_out:
            fp.write(json.dumps(f, ensure_ascii=False) + "\n")
    summary = {
        "source_pdf": PDF_PATH.name,
        "sha256": sha,
        "pages": len(pages_out),
        "figures": len(figs_out),
        "lines_by_role": {},
    }
    for p in pages_out:
        for l in p["lines"]:
            r = summary["lines_by_role"].setdefault(l["role"], {"lines": 0, "chars": 0})
            r["lines"] += 1
            r["chars"] += len(l["text"])
    (OUT_DIR / "extract_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
