"""ものづくり白書（2024年版）の下調べアシスタント（Streamlit）。

起動: start.bat（または python -X utf8 -m streamlit run app/app.py）
  先に、回答を書くLLM（既定は Strata）と Ollama（質問のベクトル化）を起動しておく。
  検索方式などの切り替えは、URLの末尾に ?dev=1 を付けると左側に出る（利用者向けには隠している）。

画面の流れ
  ホーム（質問の例と入力欄）→ 質問すると、その1問の回答の画面になる
  左側の「ホーム」でいつでも戻れる。「履歴」から過去の質問と回答を開ける（history/history.jsonl に保存）
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.answer import CITE_RE, Answer, Answerer, cited_numbers, clean_answer  # noqa: E402
from rag.config import llm_from_profile, load_config  # noqa: E402
from rag.prompt import build_proposal_messages, source_label  # noqa: E402
from rag.search import Retriever  # noqa: E402

PAGE_IMAGES = ROOT / "data" / "page_images"
HISTORY = ROOT / "history" / "history.jsonl"
EXAMPLES = [
    "設備投資の目的は、大企業と中小企業でどう違う？",
    "製造業で働く若い人は減っているの？",
    "社員の能力開発に力を入れて、効果が出ている会社の特徴は？",
    "脱炭素（GX）に向けて、国はどんな取組をしている？",
]

CSS = """
<style>
/* 右上の、実行中に動くアイコンを出さない（Stopボタンは残す） */
[data-testid="stStatusWidgetRunningIcon"],
[data-testid="stStatusWidgetRunningManIcon"],
[data-testid="stStatusWidgetNewYearsIcon"] { display: none !important; }

/* 処理中の「.」「..」「...」を繰り返す */
.working-dots::after { content: "."; animation: working-dots 1.5s steps(1, end) infinite; }
@keyframes working-dots { 0% { content: "."; } 33% { content: ".."; } 67% { content: "..."; } }
.working { color: var(--text-color, #555); opacity: 0.8; }

/* 出典カードの一番下の「たたむ」は、下線つきの文字にして押せることが分かるようにする */
.src-close-row { text-align: right; }
.src-close { display: inline-block; text-decoration: underline; cursor: pointer; font-size: 0.9rem; opacity: 0.8; }
.src-close:hover { opacity: 1; }
/* 出典カードにマウスを乗せると、回答の中の同じ番号 [n] に色を付ける（CITE_HOVER_CSS で番号ごとに作る） */
.cite { border-radius: 3px; transition: background-color 0.15s; }
/* 出典カードの中の見出しの行・抜粋・図の説明は、Streamlit が薄く（透明度60%）するので、本文と同じ濃さに戻す */
[data-testid="stExpanderDetails"] [data-testid="stCaptionContainer"],
[data-testid="stExpanderDetails"] blockquote { opacity: 1 !important; color: inherit !important; }
/* 見出しの横に Streamlit が自動で付けるリンクのボタンは使わないので出さない */
[data-testid="stHeaderActionElements"] { display: none !important; }
/* 回答の画面（「ホームに戻る」がある画面）では、出典カードを開いても画面が一番下へ飛ばないようにする。
   入力欄が下にあると、Streamlit は中身が増えるたびに一番下へ送る枠（stAppScrollToBottomContainer）を使う。
   その枠は伸ばしたままにして、外側の枠でスクロールする。回答を書いている間は、これまでどおり下へ送る */
.stApp:has(.st-key-back_home) div:has(> [data-testid="stAppScrollToBottomContainer"]) { overflow-y: auto; }
.stApp:has(.st-key-back_home) [data-testid="stAppScrollToBottomContainer"] { height: auto !important; min-height: 100%; overflow: visible !important; }
/* 一番上のバー（左側の開閉・Stop・太陽／月）は、スクロールしても常に画面の上に出すヘッダーにする。
   回答の画面では外側の枠でスクロールするため、バーをその枠の上に貼り付ける（下の中身の位置は変えない） */
.stApp:has(.st-key-back_home) [data-testid="stHeader"] { position: sticky !important; top: 0; margin-bottom: -60px; }
[data-testid="stHeader"] { border-bottom: 1px solid rgba(128, 128, 128, 0.25); }
/* ヘッダーの中央にアプリの名前を出す（左右のボタンと重ならないよう、幅が狭いときは「…」で切る） */
[data-testid="stHeader"]::after {
  content: "ものづくり白書 下調べアシスタント（2024年版）";
  position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
  max-width: calc(100% - 200px); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  font-weight: 700; font-size: 1.05rem; color: inherit; pointer-events: none;
}
/* 右上：メニュー（…）とDeployは出さず、太陽／月のボタン（#mz-theme）で明るい・暗い表示を切り替える */
[data-testid="stAppDeployButton"] { display: none !important; }
[data-testid="stMainMenu"] { position: absolute !important; width: 0 !important; overflow: hidden !important; opacity: 0 !important; pointer-events: none !important; }
[data-testid="stMainMenuPopover"] { visibility: hidden !important; }
#mz-theme { background: none; border: none; color: inherit; cursor: pointer; padding: 6px; margin: 0 4px; border-radius: 8px; display: flex; align-items: center; }
#mz-theme:hover { background: rgba(128, 128, 128, 0.18); }
/* 「ホームに戻る」も下線つきの文字 */
div[class*="st-key-back_home"] button p { text-decoration: underline; }
/* 質問の右の「もう一度回答」は右寄せ */
div[class*="st-key-reask_"] { display: flex; justify-content: flex-end; }
div[class*="st-key-reask_"] button { white-space: nowrap; }
/* 右上の「File change. Rerun / Always rerun」を出さない（.streamlit/config.toml でも見張りを止めている） */
[data-testid="stStatusWidget"]:has(label) { display: none !important; }
/* 質問・回答の左のアイコンは、基調の色（紺、.streamlit/config.toml）に合わせる。質問は紺、回答は灰色 */
[data-testid="stChatMessageAvatarUser"] { background-color: #1F4E79 !important; color: #ffffff !important; }
[data-testid="stChatMessageAvatarAssistant"] { background-color: #6B7280 !important; color: #ffffff !important; }
html[data-mz-mode="dark"] [data-testid="stChatMessageAvatarUser"] { background-color: #7FB2E5 !important; color: #171614 !important; }
html[data-mz-mode="dark"] [data-testid="stChatMessageAvatarAssistant"] { background-color: #A9A5A0 !important; color: #171614 !important; }
/* ホームの見出しの「（2024年版）」は少し小さく */
.title-edition { font-size: 0.6em; font-weight: 600; white-space: nowrap; }
/* 回答の中の見出し（## 要点 など）は本文より少し大きい程度にする */
[data-testid="stChatMessage"] h2 { font-size: 1.15rem; padding-top: 0.2rem; }
/* 回答を書いている間は、前の画面（ホームの質問の例や、前の回答）の残りを隠す */
[data-testid="stLayoutWrapper"]:has(> .st-key-asking_view) ~ * { display: none !important; }
/* 履歴の一覧は左寄せ */
div[class*="st-key-hist_"] button { justify-content: flex-start; text-align: left; }
</style>
"""

CITE_HOVER_CSS = "<style>\n" + "\n".join(
    f'.stMain:has([class*="st-key-src{n}_"]:hover) .cite-{n} '
    "{ background-color: rgba(255, 190, 0, 0.45); font-weight: 700; }"
    for n in range(1, 21)  # 資料の数は最大で12件＋BM25の補足
) + "\n</style>"

# 画面の中で動かす小さな処理（ブラウザ側）。1つの窓で1回だけ登録する
#   1. 出典カードの一番下の「たたむ」で、そのカードを閉じる
#   2. 質問を送った（または例を押した）瞬間に、質問の例を消す
#   3. 右上の太陽／月のボタン。隠したメニューの Light／Dark を代わりに押して、表示を切り替える
PAGE_JS = """
<script>
(() => {
  if (window.__mzInstalled) return;
  window.__mzInstalled = true;

  const closeCard = (el) => {
    const det = el.closest("details");
    const sum = det && det.querySelector("summary");
    if (!sum) return;
    sum.click();
    requestAnimationFrame(() => {
      const r = sum.getBoundingClientRect();
      if (r.top < 70 || r.bottom > window.innerHeight) sum.scrollIntoView({ block: "center" });
    });
  };

  const hideExamples = () => {
    document.querySelectorAll('[class*="st-key-home_examples"]').forEach((el) => { el.style.display = "none"; });
  };
  const chatText = () => (document.querySelector('[data-testid="stChatInputTextArea"]')?.value || "").trim();

  document.addEventListener("click", (e) => {
    const close = e.target.closest(".src-close");
    if (close) { closeCard(close); return; }
    if (e.target.closest('[data-testid="stChatInputSubmitButton"]') && chatText()) hideExamples();
    if (e.target.closest('[class*="st-key-ex_"]')) hideExamples();
  }, true);
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    if (e.target.classList?.contains("src-close")) { closeCard(e.target); return; }
    if (!e.shiftKey && !e.isComposing && e.target.matches?.('[data-testid="stChatInputTextArea"]') && chatText()) hideExamples();
  }, true);

  const SUN = '__SUN__';
  const MOON = '__MOON__';
  const isDark = () => {
    const app = document.querySelector(".stApp");
    const m = app && getComputedStyle(app).backgroundColor.match(/\\d+/g);
    return !!m && 0.299 * m[0] + 0.587 * m[1] + 0.114 * m[2] < 128;
  };
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const paint = () => {
    const mode = isDark() ? "dark" : "light";
    document.documentElement.dataset.mzMode = mode;  // CSS で明るい・暗い表示ごとに色を変えるための目印
    const b = document.getElementById("mz-theme");
    if (!b) return;
    if (b.dataset.mode === mode) return;
    b.dataset.mode = mode;
    b.innerHTML = mode === "dark" ? SUN : MOON;  // 押すと切り替わる先の絵
    b.title = mode === "dark" ? "明るい表示にする" : "暗い表示にする";
    b.setAttribute("aria-label", b.title);
  };
  const toggle = async () => {
    const target = isDark() ? "Light" : "Dark";
    const menuBtn = document.querySelector('[data-testid="stMainMenu"] button');
    if (!menuBtn) return;
    menuBtn.click();
    for (let t = 0; t < 1500; t += 50) {
      const item = document.querySelector(`[data-testid="stMainMenuItem-theme-${target}"]`);
      if (item) { item.click(); break; }
      await sleep(50);
    }
    await sleep(100);
    if (document.querySelector('[data-testid="stMainMenuPopover"]')) {
      document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    }
    await sleep(100);
    paint();
  };
  const ensureButton = () => {
    const menu = document.querySelector('[data-testid="stMainMenu"]');
    if (!menu) return;
    let b = document.getElementById("mz-theme");
    if (!b) {
      b = document.createElement("button");
      b.id = "mz-theme";
      b.type = "button";
      b.addEventListener("click", toggle);
    }
    if (b.nextSibling !== menu) menu.parentElement.insertBefore(b, menu);
    paint();
  };
  ensureButton();
  setInterval(ensureButton, 800);
})();
</script>
"""

# 太陽／月の絵（SVG）。st.html は、文字の中に「<」と英字が続くスクリプトを安全のため消すので、
# スクリプトに入れるときは「<」を \x3c と書く
SUN_SVG = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>'
MOON_SVG = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11z"/></svg>'
PAGE_JS = PAGE_JS.replace("__SUN__", SUN_SVG.replace("<", r"\x3c")).replace("__MOON__", MOON_SVG.replace("<", r"\x3c"))

st.set_page_config(page_title="ものづくり白書 下調べアシスタント（2024年版）", layout="centered", initial_sidebar_state="expanded")
st.markdown(CSS + CITE_HOVER_CSS, unsafe_allow_html=True)
st.html(PAGE_JS, unsafe_allow_javascript=True)


# ---------------------------------------------------------------- 準備


@st.cache_resource(show_spinner="検索の準備をしています…")
def get_retriever(tokenizer: str, embed_model: str) -> Retriever:
    return Retriever(tokenizer=tokenizer, embed_model=embed_model)


def settings_and_sidebar() -> dict:
    cfg = load_config()
    s = {"llm": cfg["llm"], "method": cfg["search_method"], "k": cfg["top_k"], "cfg": cfg,
         "cps": cfg.get("display_chars_per_sec", 40)}
    with st.sidebar:
        if st.button("ホーム", key="nav_home", use_container_width=True):
            go_home()
        st.markdown("**履歴**")
        hist = load_history()
        if not hist:
            st.caption("まだ質問がありません")
        for e in reversed(hist[-30:]):
            label = e["question"] if len(e["question"]) <= 34 else e["question"][:33] + "…"
            current = st.session_state.get("view") == ("qa", e["id"])
            if st.button(("▶ " if current else "") + label, key=f"hist_{e['id']}", type="tertiary",
                         help=f"{e['created_at']}　{e['question']}"):
                st.session_state.view = ("qa", e["id"])
                st.rerun()
        if st.query_params.get("dev") == "1":
            st.divider()
            st.subheader("開発者向けの設定")
            profiles = list(cfg["llm_profiles"])
            s["llm"] = st.selectbox("回答を書くLLM", profiles, index=profiles.index(cfg["llm"]),
                                    format_func=lambda p: cfg["llm_profiles"][p]["label"])
            methods = ["vector", "vector_bm25", "hybrid", "bm25"]
            s["method"] = st.selectbox("検索方式", methods, index=methods.index(cfg["search_method"]))
            s["k"] = st.slider("検索で渡す資料の数（vector_bm25 はこれにBM25の補足を足す）", 3, 12, cfg["top_k"])
    return s


def go_home() -> None:
    st.session_state.view = "home"
    st.rerun()


# ---------------------------------------------------------------- 履歴（ファイルに保存）


def load_history() -> list[dict]:
    if not HISTORY.exists():
        return []
    with open(HISTORY, encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def save_history(entries: list[dict]) -> None:
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    tmp = HISTORY.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fp:
        for e in entries:
            fp.write(json.dumps(e, ensure_ascii=False) + "\n")
    tmp.replace(HISTORY)


def add_history(entry: dict) -> None:
    entries = load_history()
    entries.append(entry)
    save_history(entries)


def update_history(entry_id: str, **fields) -> None:
    entries = load_history()
    for e in entries:
        if e["id"] == entry_id:
            e.update(fields)
    save_history(entries)


def chunks_of(entry: dict, retriever: Retriever) -> list[dict]:
    """履歴には資料のIDだけを保存しているので、検索用データから中身を引き直す。"""
    by_id = {c["chunk_id"]: c for c in retriever.chunks}
    return [by_id[cid] for cid in entry["chunk_ids"] if cid in by_id]


# ---------------------------------------------------------------- 表示の部品


def working(text: str) -> str:
    return f'<span class="working">{text}<span class="working-dots"></span></span>'


def stream_into(placeholder, gen, chars_per_sec: float, show=lambda t: t) -> str:
    """LLMの出力を別のスレッドで受け取りながら、画面には1秒に chars_per_sec 文字の速さで少しずつ出す。

    LLM（Strata）は書き始めると速く、そのまま出すと一度に出たように見えるため、表示の速さをそろえる。
    LLMの方が遅いときは、届いた端から出す。終わったら後始末をした文章で置き換える。
    show は画面に出す前の変換（出典番号の振り直し）。返すのは変換前の文章。
    """
    pieces: list[str] = []
    errors: list[BaseException] = []
    done, stop = threading.Event(), threading.Event()

    def pull() -> None:
        try:
            for piece in gen:
                pieces.append(piece)
                if stop.is_set():  # 画面を離れたら、LLMからの受け取りもやめる
                    break
        except Exception as e:  # noqa: BLE001  表示側で知らせる
            errors.append(e)
        finally:
            done.set()

    threading.Thread(target=pull, daemon=True).start()
    shown, budget, last = 0, 0.0, time.monotonic()
    try:
        while True:
            text = "".join(pieces)
            now = time.monotonic()
            if shown < len(text):
                budget += (now - last) * chars_per_sec
                step = int(budget)
                if step:
                    shown = min(len(text), shown + step)
                    budget -= step
                    placeholder.markdown(show(text[:shown]) + "▌")
            elif done.is_set():
                break
            else:
                budget = 0.0  # LLMを待っている間は、速さの貯金をしない
            last = now
            time.sleep(0.05)
    finally:
        stop.set()
    if errors:
        raise errors[0]
    text = clean_answer("".join(pieces))
    placeholder.markdown(show(text))
    return text


# 行の頭（箇条書きの記号や太字の ** のあと）の [n] は、項目の見出しとして付いた番号なので色付けしない
LABEL_HEAD_RE = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)?(?:\*\*|__)?\s*$")


def with_cite_marks(text: str) -> str:
    """文章の中の出典番号 [n] を <span class="cite cite-n"> で囲む。出典カードにマウスを乗せたときの色付けに使う。"""
    text = text.replace("<", "&lt;")  # LLMの文章に混じったタグは、そのまま文字として出す

    def mark(m: re.Match) -> str:
        line_head = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
        if LABEL_HEAD_RE.match(line_head):
            return m.group(0)
        return f'<span class="cite cite-{m.group(1)}">{m.group(0)}</span>'

    return CITE_RE.sub(mark, text)


# ---- 出典番号の振り直し（画面に出すときだけ）
# LLMには検索の順位どおり [1]〜[8] の番号で資料を渡すので、使わなかった資料の番号は飛ぶ（1, 2, 7 など）。
# 画面では、回答→提案の順に、出てきた順の通し番号 [1] [2] [3] … に振り直す。
# 履歴に保存する文章と評価は、LLMが書いたままの番号を使う。


def display_numbers(n_chunks: int, *texts: str) -> dict[int, int]:
    """LLMが付けた番号 → 画面の番号。texts を前から読み、初めて出てきた順に 1, 2, 3 … を割り当てる。"""
    mapping: dict[int, int] = {}
    for t in texts:
        for n in cited_numbers(t or ""):
            if 1 <= n <= n_chunks:  # 渡していない番号（LLMの書き誤り）は振り直さない
                mapping.setdefault(n, len(mapping) + 1)
    return mapping


def renumber(text: str, mapping: dict[int, int]) -> str:
    return CITE_RE.sub(lambda m: f"[{mapping.get(int(m.group(1)), int(m.group(1)))}]", text)


def source_card(entry_id: str, n: int, c: dict, part: str = "a") -> None:
    """出典カード。見出しを押すとその場で下に開く（画面は読み込み直さない）。一番下の「たたむ」でも閉じられる。

    key の st-key-src{n}_… は、マウスを乗せたときに回答の中の [n] に色を付ける CSS で使う。
    part は回答（a）と提案（p）の区別。同じ資料のカードが両方に出ても key が重ならないようにする。
    """
    key = f"src{n}_{part}_{entry_id}".replace("-", "_")
    with st.expander(f"[{n}] {source_label(c)}", key=key):
        st.caption(c["heading_path"])
        # 図表は、表の行（| …）や小見出し（### …）の前まで（タイトルと説明文）を抜粋にする
        body = c["text"]
        if c.get("kind") == "figure":
            head = []
            for line in body.splitlines():
                if line.startswith(("|", "#")):
                    break
                head.append(line)
            body = "\n".join(head) or body
        excerpt = body[:220] + ("…" if len(body) > 220 else "")
        st.markdown("> " + excerpt.replace("\n", "\n> "))
        fig = c.get("figure_id")
        img = ROOT / c["image"] if c.get("image") and fig and not fig.startswith("p") else None
        if img and img.exists():
            st.image(str(img), caption=f"{fig}（PDF {c['pdf_pages'][0]}ページ）")
        else:
            for pg, printed in list(zip(c["pdf_pages"], c["printed_pages"]))[:2]:
                path = PAGE_IMAGES / f"p{pg:03d}.png"
                if path.exists():
                    st.image(str(path), caption=f"PDF {pg}ページ（白書の{printed}ページ）")
        st.markdown('<div class="src-close-row"><span class="src-close" role="button" tabindex="0">▲ この出典をたたむ</span></div>',
                    unsafe_allow_html=True)


def render_sources(entry_id: str, cited: list[int], chunks: list[dict], mapping: dict[int, int],
                   part: str = "a") -> None:
    """文章の中で使われた番号の出典カードを、画面の番号の順に並べる。part は回答（a）と提案（p）の区別。

    cited は LLM が付けた番号。カードには mapping で振り直した画面の番号を出す。
    """
    shown = sorted((mapping[n], n) for n in set(cited) if n in mapping)
    if not shown:
        return
    where = "回答" if part == "a" else "提案"
    st.caption(f"出典（番号は{where}の中の [ ] に対応。押すと開きます。マウスを乗せると、文章の中の同じ番号に色が付きます）")
    for new, n in shown:
        source_card(entry_id, new, chunks[n - 1], part)


def render_header() -> None:
    st.markdown('<h1>ものづくり白書<br>下調べアシスタント<span class="title-edition">（2024年版）</span></h1>',
                unsafe_allow_html=True)
    st.caption("2024年版ものづくり白書（経済産業省・厚生労働省・文部科学省）の内容から答えます。  \n"
               "質問ごとに独立して答えるため、前の質問は踏まえません。  \n"
               "AIが作る回答には誤りが含まれることがあります。数値や事例は出典で確かめてください。")


# ---------------------------------------------------------------- 画面


def view_home() -> None:
    render_header()
    # 質問を送った瞬間にブラウザ側で消せるよう、key（st-key-home_examples）を付けた枠に入れる
    with st.container(key="home_examples"):
        st.markdown("**質問の例**")
        cols = st.columns(2)
        for j, ex in enumerate(EXAMPLES):
            if cols[j % 2].button(ex, key=f"ex_{j}", use_container_width=True):
                st.session_state.pending_question = ex
                st.session_state.view = "asking"
                st.rerun()


def view_asking(settings: dict) -> None:
    """質問を受けて、回答を書きながら表示する。終わったら履歴に保存して、その回答の画面に移る。"""
    question = st.session_state.pop("pending_question", None)
    if not question:
        go_home()
    cfg = settings["cfg"]
    retriever = get_retriever(cfg["tokenizer"], cfg["embed_model"])
    profile = cfg["llm_profiles"][settings["llm"]]
    answerer = Answerer.from_config(retriever, llm_from_profile(profile), cfg, settings["method"], settings["k"])
    # 前の画面の部品は、この回答を書き終えるまで薄く残る。key を付けた枠に入れ、CSS でその後ろを隠す
    with st.container(key="asking_view"):
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            ph = st.empty()
            ph.markdown(working("白書を探して、回答を書いています"), unsafe_allow_html=True)
            ans = Answer(question=question)
            try:
                # 最初の文字が来るまでは「書いています...」を出したまま。届いた分を、決めた速さで少しずつ表示する
                stream_into(ph, answerer.stream(question, ans), settings["cps"],
                            show=lambda t: renumber(t, display_numbers(len(ans.chunks), t)))
            except Exception as e:  # LLMに届かない、時間切れなど。画面を止めずに知らせる
                ph.error(f"回答を書けませんでした：{e}\n\n回答を書くLLM（{profile['label']}）が起動しているか確かめてください。")
                return
    entry = {
        "id": datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "question": question,
        "answer": ans.text,
        "cited": ans.cited,
        "chunk_ids": [c["chunk_id"] for c in ans.chunks],
        "proposal": None,
        "llm": settings["llm"],
        "method": settings["method"],
    }
    add_history(entry)
    st.session_state.view = ("qa", entry["id"])
    st.rerun()


def view_qa(entry_id: str, settings: dict) -> None:
    entry = next((e for e in load_history() if e["id"] == entry_id), None)
    if entry is None:
        go_home()
    cfg = settings["cfg"]
    retriever = get_retriever(cfg["tokenizer"], cfg["embed_model"])
    chunks = chunks_of(entry, retriever)
    if st.button("← ホームに戻る", key="back_home", type="tertiary"):
        go_home()
    with st.chat_message("user"):
        q_col, btn_col = st.columns([4, 1.3], vertical_alignment="center")
        q_col.markdown(entry["question"])
        # 同じ質問にもう一度答えさせる。新しい回答は履歴に別に残し、前の回答も履歴から開ける
        if btn_col.button("もう一度回答", key=f"reask_{entry_id}", icon=":material/refresh:", type="tertiary",
                          help="同じ質問に、もう一度回答させます（前の回答は履歴に残ります）"):
            st.session_state.pending_question = entry["question"]
            st.session_state.view = "asking"
            st.rerun()
    with st.chat_message("assistant"):
        # 出典番号は、回答→提案の順に出てきた順の通し番号に振り直して出す
        mapping = display_numbers(len(chunks), entry["answer"], entry.get("proposal") or "")
        st.markdown(with_cite_marks(renumber(entry["answer"], mapping)), unsafe_allow_html=True)
        render_sources(entry_id, entry["cited"], chunks, mapping)
        if entry.get("proposal"):
            st.divider()
            st.markdown("**ここからはAIの提案です（白書の内容ではありません）**")
            st.markdown(with_cite_marks(renumber(entry["proposal"], mapping)), unsafe_allow_html=True)
            # 提案が白書の数値や事例を使った箇所の出典（前に保存した提案は、番号を文章から数え直す）
            render_sources(entry_id, entry.get("proposal_cited") or cited_numbers(entry["proposal"]), chunks, mapping, "p")
        elif st.session_state.get("proposing") == entry_id:
            st.divider()
            st.markdown("**ここからはAIの提案です（白書の内容ではありません）**")
            ph = st.empty()
            ph.markdown(working("自社で検討する項目の案を考えています"), unsafe_allow_html=True)
            llm = llm_from_profile(cfg["llm_profiles"][settings["llm"]])
            try:
                text = stream_into(ph, llm.stream(build_proposal_messages(entry["question"], entry["answer"], chunks)),
                                   settings["cps"],
                                   show=lambda t: renumber(t, display_numbers(len(chunks), entry["answer"], t)))
            except Exception as e:
                ph.error(f"案を書けませんでした：{e}")
                st.session_state.pop("proposing", None)
                return
            update_history(entry_id, proposal=text, proposal_cited=cited_numbers(text))
            st.session_state.pop("proposing", None)
            st.rerun()
        elif st.button("自社で検討する項目の案を出す", key=f"propose_{entry_id}"):
            st.session_state.proposing = entry_id
            st.rerun()


def main() -> None:
    settings = settings_and_sidebar()
    st.session_state.setdefault("view", "home")

    question = st.chat_input("白書について知りたいことを入力してください")
    if question:
        st.session_state.pending_question = question
        st.session_state.view = "asking"

    # 画面全体を1つの枠に描く。画面が切り替わると、前の画面の部品がすぐに消える
    # （枠を使わないと、回答を待つ間ホームの質問の例が薄く残って見える）
    with st.empty().container():
        view = st.session_state.view
        if view == "asking":
            view_asking(settings)
        elif isinstance(view, tuple) and view[0] == "qa":
            view_qa(view[1], settings)
        else:
            view_home()


main()
