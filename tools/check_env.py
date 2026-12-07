"""起動の前に、必要なものがそろっているかを確かめ、足りないデータは作る。

確かめること（上から順に。止まったら案内を表示して終わる）
  1. Pythonのパッケージ
  2. 白書のPDF（document.pdf）
  3. 検索用データ：PDFの読み取り結果・ページ画像・チャンク。なければ ingest/ のスクリプトで作る
  4. Ollama と、ベクトル化のモデル（qwen3-embedding 8B）
  5. 回答を書くLLM（config.json の "llm"、または環境変数 RAG_LLM）
     Strata が起動していなければ、config.json の strata_home があれば別の窓で起動して待つ
  6. チャンクのベクトル。なければ作る（GPUで約1分）

使い方: python -X utf8 tools/check_env.py   （start.bat から呼ばれる）
"""

from __future__ import annotations

import hashlib
import importlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PDF_SHA256 = "c7dc04261e5320cb3a069091bfba74835e10371894738a3864c5359594ad5357"
PACKAGES = ["pdfplumber", "pypdfium2", "numpy", "requests", "sudachipy", "sudachidict_core", "streamlit"]
OLLAMA = "http://localhost:11434"


def ok(msg: str) -> None:
    print(f"  [OK] {msg}")


def ng(msg: str, hint: str) -> None:
    print(f"  [NG] {msg}\n       → {hint}")
    sys.exit(1)


def run(script: str) -> None:
    print(f"       {script} を実行しています…")
    subprocess.run([sys.executable, "-X", "utf8", str(ROOT / script)], check=True, cwd=ROOT)


def check_packages() -> None:
    missing = []
    for p in PACKAGES:
        try:
            importlib.import_module(p)
        except ImportError:
            missing.append(p)
    if missing:
        ng(f"Pythonのパッケージが足りません：{', '.join(missing)}", "pip install -r requirements.txt")
    ok("Pythonのパッケージ")


def check_pdf() -> None:
    pdf = ROOT / "document.pdf"
    if not pdf.exists():
        ng("document.pdf がありません",
           "2024年版ものづくり白書のPDF（https://www.meti.go.jp/report/whitepaper/mono/2024/pdf/all.pdf）を、"
           "このフォルダに document.pdf という名前で置いてください")
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        print("  [注意] document.pdf が、作成時に使ったPDFと違います。ページや図表の対応がずれることがあります")
    else:
        ok("白書のPDF")


def check_data() -> None:
    if not (ROOT / "data/extracted/pages.jsonl").exists():
        run("ingest/extract_pdf.py")
    if len(list((ROOT / "data/page_images").glob("p*.png"))) < 340:
        run("ingest/render_pages.py")
    if not (ROOT / "data/corpus/chunks.jsonl").exists():
        run("ingest/build_corpus.py")
    if not (ROOT / "data/corpus/figure_chunks.jsonl").exists():
        if not (ROOT / "curation/figures/C2a_figures.jsonl").exists():
            print("  [注意] 図表の書き起こし（curation/figures/）がないため、図表は検索に入りません")
        else:
            run("ingest/build_figure_corpus.py")
    ok("検索用データ（本文・図表・ページ画像）")


def ollama_models() -> list[str]:
    import requests

    try:
        r = requests.get(f"{OLLAMA}/api/tags", timeout=5)
        r.raise_for_status()
    except Exception:
        ng("Ollama に接続できません", "Ollama を起動してください（https://ollama.com からインストール）")
    return [m["name"] for m in r.json().get("models", [])]


def check_embed(cfg: dict, models: list[str]) -> None:
    m = cfg["embed_model"]
    if m not in models:
        ng(f"ベクトル化のモデル {m} がありません", f"ollama pull {m}")
    ok(f"ベクトル化のモデル（{m}）")


def strata_ready(base_url: str) -> bool:
    import requests

    try:
        return requests.get(f"{base_url}/models", timeout=3).ok
    except Exception:
        return False


def check_llm(cfg: dict, models: list[str]) -> None:
    name = cfg["llm"]
    prof = cfg["llm_profiles"][name]
    if prof["backend"] == "ollama":
        if prof["model"] not in models:
            ng(f"LLM {prof['model']} がありません", f"ollama pull {prof['model']}")
        ok(f"回答を書くLLM：{prof['label']}")
        return
    if strata_ready(prof["base_url"]):
        ok(f"回答を書くLLM：{prof['label']}（起動済み）")
        return
    home = Path(prof.get("strata_home", ""))
    launcher = home / "control" / "bin" / "strata.cmd"
    if not prof.get("strata_home") or not launcher.exists():
        ng(f"{prof['label']} に接続できません（{prof['base_url']}）",
           "Strata を起動するか、Ollama 版で起動してください：start.bat qwen36")
    print("       Strata を別の窓で起動します。初回の読み込みに1〜3分かかり、その間PCが重くなります…")
    subprocess.Popen(
        ["cmd", "/c", str(launcher), "serve", "--profile", str(home / prof["strata_run_config"]), "--offline"],
        cwd=home, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
    )
    for _ in range(300):
        if strata_ready(prof["base_url"]):
            ok(f"回答を書くLLM：{prof['label']}（起動しました）")
            return
        time.sleep(1)
    ng("Strata の起動を5分待ちましたが、応答がありません", "Strata の窓に出ている表示を確認してください")


def check_index(cfg: dict) -> None:
    from rag.search import Retriever

    print("       検索の準備をしています（ベクトルがなければ作ります。GPUで約1分）…")
    r = Retriever(tokenizer=cfg["tokenizer"], embed_model=cfg["embed_model"])
    ok(f"検索の準備（チャンク {len(r.chunks)}件）")


def main() -> None:
    print("起動の前の確認")
    check_packages()
    from rag.config import load_config

    cfg = load_config()
    check_pdf()
    check_data()
    models = ollama_models()
    check_embed(cfg, models)
    check_llm(cfg, models)
    check_index(cfg)
    print("確認が終わりました。画面を起動します。\n")


if __name__ == "__main__":
    main()
