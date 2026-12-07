"""文章をベクトルにする（Ollamaの埋め込みモデル）。作ったベクトルはファイルに保存して使い回す。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import requests

OLLAMA_URL = "http://localhost:11434"

# 質問の側にだけ付ける指示（Qwen3-Embedding は質問に指示文を付ける使い方を推奨している）
QUERY_INSTRUCTIONS = {
    "qwen3-embedding": "Instruct: 質問に答えるための根拠が書かれた、ものづくり白書の本文や図表を探す\nQuery: ",
}


def query_prefix(model: str) -> str:
    for key, prefix in QUERY_INSTRUCTIONS.items():
        if model.startswith(key):
            return prefix
    return ""


class OllamaEmbedder:
    def __init__(self, model: str, num_ctx: int = 4096, batch: int = 16, timeout: int = 600, query_on_cpu: bool = True):
        self.model, self.num_ctx, self.batch, self.timeout = model, num_ctx, batch, timeout
        # 質問のベクトル化はCPUで行う。GPUは回答を書くLLMに空けておき、モデルの入れ替えで待たないようにする
        self.query_on_cpu = query_on_cpu

    def _embed(self, texts: list[str], cpu: bool = False) -> np.ndarray:
        options = {"num_ctx": self.num_ctx}
        if cpu:
            options["num_gpu"] = 0
        r = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": self.model, "input": texts, "options": options, "keep_alive": "30m"},
            timeout=self.timeout,
        )
        r.raise_for_status()
        v = np.asarray(r.json()["embeddings"], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def unload(self) -> None:
        """読み込み済みのモデルを外す（CPUで載せた質問用のモデルを、文書用にGPUで載せ直すため）。"""
        requests.post(f"{OLLAMA_URL}/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=60)

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        if self.query_on_cpu:
            self.unload()
        out = []
        for i in range(0, len(texts), self.batch):
            out.append(self._embed(texts[i : i + self.batch]))
        return np.vstack(out)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([query_prefix(self.model) + text], cpu=self.query_on_cpu)[0]


def safe_name(model: str) -> str:
    return model.replace(":", "_").replace("/", "_")


def text_hash(texts: list[str]) -> str:
    return hashlib.sha256("\n\x1e".join(texts).encode("utf-8")).hexdigest()[:16]


def load_or_build(embedder: OllamaEmbedder, ids: list[str], texts: list[str], index_dir: Path) -> np.ndarray:
    """チャンクの文章が前回と同じなら保存したベクトルを読み、違えば作り直す。"""
    index_dir.mkdir(parents=True, exist_ok=True)
    base = index_dir / f"emb_{safe_name(embedder.model)}"
    meta_path, vec_path = base.with_suffix(".json"), base.with_suffix(".npy")
    h = text_hash(texts)
    if meta_path.exists() and vec_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("hash") == h and meta.get("ids") == ids:
            return np.load(vec_path)
    vecs = embedder.embed_docs(texts)
    np.save(vec_path, vecs)
    meta_path.write_text(json.dumps({"model": embedder.model, "hash": h, "ids": ids}, ensure_ascii=False), encoding="utf-8")
    return vecs
