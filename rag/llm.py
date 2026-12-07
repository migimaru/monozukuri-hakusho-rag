"""手元のLLM（Ollama）に回答を書かせる。書いた端から少しずつ返す（画面で書きながら表示するため）。"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import requests

OLLAMA_URL = "http://localhost:11434"


@dataclass
class GenStats:
    model: str
    first_token_sec: float | None = None  # 最初の文字が出るまでの秒数
    total_sec: float | None = None
    eval_tokens: int | None = None  # 書いたトークン数
    tokens_per_sec: float | None = None
    prompt_tokens: int | None = None
    extra: dict = field(default_factory=dict)


class ThinkFilter:
    """回答の前に出る「考える過程」（<think>…</think>）を取り除く。
    Ollamaの think=false が効かないモデル（古いテンプレートのqwen3など）があるため、文字列の側でも除く。"""

    DECIDE_CHARS = 30  # 冒頭がこの文字数になってもタグがなければ、考える過程はないとみなす

    def __init__(self) -> None:
        self.buf = ""
        self.state = "start"  # start → thinking → pass

    def feed(self, piece: str) -> str:
        if self.state == "pass":
            return piece
        self.buf += piece
        if "</think>" in self.buf:
            rest = self.buf.split("</think>", 1)[1].lstrip()
            self.state, self.buf = "pass", ""
            return rest
        head = self.buf.lstrip()
        if head.startswith("<think>") or self.state == "thinking":
            self.state = "thinking"
            return ""
        if len(head) >= self.DECIDE_CHARS:
            self.state, out, self.buf = "pass", self.buf, ""
            return out
        return ""

    def flush(self) -> str:
        if self.state == "thinking":
            return ""  # 考えている途中で終わった。回答はない
        out, self.buf = self.buf, ""
        return out


class OllamaChat:
    def __init__(self, model: str, num_ctx: int = 16384, temperature: float = 0.2, think: bool = False,
                 timeout: int = 900):
        self.model, self.num_ctx, self.temperature, self.think, self.timeout = model, num_ctx, temperature, think, timeout

    def _messages(self, messages: list[dict]) -> list[dict]:
        """qwen3系で考える過程を止めるときは、最後の質問に /no_think を付ける（think=false が効かないモデル向け）。"""
        if self.think or not self.model.startswith("qwen3"):
            return messages
        out = [dict(m) for m in messages]
        out[-1]["content"] += "\n/no_think"
        return out

    def stream(self, messages: list[dict], stats: GenStats | None = None) -> Iterator[str]:
        """回答の文字列を少しずつ返す。考える過程（thinking）は返さない。"""
        t0 = time.perf_counter()
        body = {
            "model": self.model,
            "messages": self._messages(messages),
            "stream": True,
            "think": self.think,
            "keep_alive": "30m",
            "options": {"num_ctx": self.num_ctx, "temperature": self.temperature},
        }
        filt = ThinkFilter()
        with requests.post(f"{OLLAMA_URL}/api/chat", json=body, stream=True, timeout=self.timeout) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                d = json.loads(line)
                if "error" in d:
                    raise RuntimeError(d["error"])
                piece = filt.feed(d.get("message", {}).get("content", ""))
                if d.get("done"):
                    piece += filt.flush()
                if piece:
                    if stats is not None and stats.first_token_sec is None:
                        stats.first_token_sec = time.perf_counter() - t0
                    yield piece
                if d.get("done") and stats is not None:
                    stats.total_sec = time.perf_counter() - t0
                    stats.eval_tokens = d.get("eval_count")
                    stats.prompt_tokens = d.get("prompt_eval_count")
                    if d.get("eval_duration"):
                        stats.tokens_per_sec = d["eval_count"] / (d["eval_duration"] / 1e9)

    def generate(self, messages: list[dict]) -> tuple[str, GenStats]:
        stats = GenStats(model=self.model)
        text = "".join(self.stream(messages, stats))
        return text, stats


class OpenAICompatChat:
    """OpenAI互換のAPI（Strataなど）に回答を書かせる。使い方は OllamaChat と同じ。"""

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:8080/v1", temperature: float = 0.2,
                 think: bool = False, max_tokens: int = 8192, timeout: int = 900):
        # max_tokens には考える過程の分も数えられるため、回答の長さより十分大きくしておく
        self.model, self.base_url, self.temperature = model, base_url, temperature
        self.think, self.max_tokens, self.timeout = think, max_tokens, timeout

    def stream(self, messages: list[dict], stats: GenStats | None = None) -> Iterator[str]:
        t0 = time.perf_counter()
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream_options": {"include_usage": True},
            # Qwen系のテンプレートで考える過程を切り替える（対応しないサーバーでは無視される）
            "chat_template_kwargs": {"enable_thinking": self.think},
        }
        filt = ThinkFilter()
        n_pieces = 0
        truncated = False
        with requests.post(f"{self.base_url}/chat/completions", json=body, stream=True, timeout=self.timeout) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=False):
                if not line or not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                d = json.loads(data)
                if d.get("usage") and stats is not None:
                    stats.eval_tokens = d["usage"].get("completion_tokens")
                    stats.prompt_tokens = d["usage"].get("prompt_tokens")
                for ch in d.get("choices", []):
                    if ch.get("finish_reason") == "length":
                        truncated = True
                    piece = filt.feed((ch.get("delta") or {}).get("content") or "")
                    if piece:
                        n_pieces += 1
                        if stats is not None and stats.first_token_sec is None:
                            stats.first_token_sec = time.perf_counter() - t0
                        yield piece
        rest = filt.flush()
        if rest:
            if stats is not None and stats.first_token_sec is None:
                stats.first_token_sec = time.perf_counter() - t0
            yield rest
        if truncated:
            yield "\n\n（回答が長さの上限に達したため、ここで切れています）"
        if stats is not None:
            stats.extra["truncated"] = truncated
            stats.total_sec = time.perf_counter() - t0
            if stats.eval_tokens and stats.first_token_sec is not None and stats.total_sec > stats.first_token_sec:
                stats.tokens_per_sec = stats.eval_tokens / (stats.total_sec - stats.first_token_sec)

    def generate(self, messages: list[dict]) -> tuple[str, GenStats]:
        stats = GenStats(model=self.model)
        text = "".join(self.stream(messages, stats))
        return text, stats


def make_llm(model: str, think: bool = False):
    """モデル名から使う部品を選ぶ。「strata:」で始まる名前はStrata（OpenAI互換）、それ以外はOllama。"""
    if model.startswith("strata:"):
        return OpenAICompatChat(model.split(":", 1)[1], think=think)
    return OllamaChat(model, think=think)
