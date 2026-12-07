"""ページと図表の画像を作る（pypdfium2）。

出力
  data/page_images/p001.png …      全ページ。画面の出典カードで表示する（約110dpi）
  data/figure_images/図232-6.png …  図表の範囲を切り出した画像。図表の書き起こしと出典カードに使う（300dpi）
  data/review_pages/p114.png …      タイトルのない図表や表が残っているページ。書き起こしの確認用（200dpi）

使い方: python ingest/render_pages.py   （先に ingest/extract_pdf.py を実行しておく）
"""

from __future__ import annotations

import json
from pathlib import Path

import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT / "document.pdf"
EXTRACTED = ROOT / "data" / "extracted"
PAGE_DIR = ROOT / "data" / "page_images"
FIG_DIR = ROOT / "data" / "figure_images"
REVIEW_DIR = ROOT / "data" / "review_pages"

PAGE_DPI = 110
FIG_DPI = 300
REVIEW_DPI = 200
MARGIN_PT = 6  # 図表の切り出しで上下左右に足す余白
REVIEW_MIN_OTHER_LINES = 8  # 未分類の行がこれ以上あるページを確認用に出す


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fp:
        return [json.loads(line) for line in fp]


def review_pages(pages: list[dict]) -> list[int]:
    """図表のタイトルの外に、未分類の小さな文字（図や表の中身らしいもの）が多く残るページ。"""
    out = []
    for p in pages:
        n_other = sum(1 for l in p["lines"] if l["role"] == "other")
        if n_other >= REVIEW_MIN_OTHER_LINES:
            out.append(p["pdf_page"])
    return out


def main() -> None:
    pages = load_jsonl(EXTRACTED / "pages.jsonl")
    figures = load_jsonl(EXTRACTED / "figures.jsonl")
    review = set(review_pages(pages))
    # コラムの中の番号のない図があるページ（目で確かめて足したもの）も、確認用に出す
    review_json = EXTRACTED / "review_pages.json"
    old = json.loads(review_json.read_text(encoding="utf-8")) if review_json.exists() else {}
    column_pages = old.get("column_figure_pages", [])
    review |= set(column_pages)
    figs_by_page: dict[int, list[dict]] = {}
    for f in figures:
        figs_by_page.setdefault(f["pdf_page"], []).append(f)

    for d in (PAGE_DIR, FIG_DIR, REVIEW_DIR):
        d.mkdir(parents=True, exist_ok=True)

    doc = pdfium.PdfDocument(str(PDF_PATH))
    seen_ids: dict[str, int] = {}
    for i in range(len(doc)):
        pdf_page = i + 1
        page = doc[i]
        page.render(scale=PAGE_DPI / 72).to_pil().save(PAGE_DIR / f"p{pdf_page:03d}.png", optimize=True)
        if pdf_page in review:
            page.render(scale=REVIEW_DPI / 72).to_pil().save(REVIEW_DIR / f"p{pdf_page:03d}.png", optimize=True)

        for f in figs_by_page.get(pdf_page, []):
            x0, top, x1, bottom = f["bbox"]
            width, height = page.get_size()
            # pdfium の crop は (左, 下, 右, 上) の余白で指定する
            crop = (
                max(0, x0 - MARGIN_PT),
                max(0, height - bottom - MARGIN_PT),
                max(0, width - x1 - MARGIN_PT),
                max(0, top - MARGIN_PT),
            )
            name = f["figure_id"]
            seen_ids[name] = seen_ids.get(name, 0) + 1
            if seen_ids[name] > 1:  # 同じ番号が別ページに続く図表
                name = f"{name}_{seen_ids[name]}"
            page.render(scale=FIG_DPI / 72, crop=crop).to_pil().save(FIG_DIR / f"{name}.png", optimize=True)
        if pdf_page % 50 == 0:
            print(f"{pdf_page}ページまで処理")

    out = {
        "rule": f"図表のタイトルの外に未分類の行が{REVIEW_MIN_OTHER_LINES}行以上あるページ",
        "pages": sorted(review),
    }
    if column_pages:
        out["column_figure_pages"] = column_pages
        out["column_figure_rule"] = old.get("column_figure_rule")
    review_json.write_text(
        json.dumps(
            out,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"ページ画像 {len(doc)}枚、図表画像 {sum(seen_ids.values())}枚、確認用ページ {len(review)}枚")


if __name__ == "__main__":
    main()
