"""設定（config.json）を読む。

使うLLMは config.json の "llm" で選ぶ。環境変数 RAG_LLM があれば、そちらを優先する。
  strata       Strata（本番の既定。メモリ約38GB・GPU約9GBを使う）
  qwen36       Ollama の qwen3.6:35b-a3b（Strataがない環境向け。考える過程あり）
  qwen36-fast  同じモデルで考える過程なし（速いが、指示の守り方が少し落ちる）
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from rag.llm import OllamaChat, OpenAICompatChat

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"


def load_config() -> dict:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["llm"] = os.environ.get("RAG_LLM", cfg["llm"])
    if cfg["llm"] not in cfg["llm_profiles"]:
        raise ValueError(f"config.json に LLM の設定 '{cfg['llm']}' がない（{', '.join(cfg['llm_profiles'])}）")
    return cfg


def llm_from_profile(profile: dict):
    if profile["backend"] == "openai":
        return OpenAICompatChat(profile["model"], base_url=profile["base_url"], think=profile.get("think", False))
    if profile["backend"] == "ollama":
        return OllamaChat(profile["model"], think=profile.get("think", False))
    raise ValueError(profile["backend"])


def make_llm_from_config(cfg: dict | None = None):
    cfg = cfg or load_config()
    return llm_from_profile(cfg["llm_profiles"][cfg["llm"]])
