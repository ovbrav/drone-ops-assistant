"""Tiny client for an OpenAI-compatible local server (LM Studio: http://localhost:1234/v1).

Standard library only. Nothing leaves the machine: the default base URL is localhost.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import numpy as np

DEFAULT_BASE = os.environ.get("DRONEOPS_BASE_URL", "http://localhost:1234/v1")
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


class ServerError(RuntimeError):
    pass


def _post(url: str, payload: dict, timeout: float, stream: bool = False):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise ServerError(f"{url}: HTTP {e.code} {e.read()[:300]!r}") from e
    except urllib.error.URLError as e:
        raise ServerError(f"can't reach {url} ({e.reason}). Is LM Studio's server running? "
                          "LM Studio > Developer > Start server, or `lms server start`.") from e
    if stream:
        return resp
    with resp:
        return json.loads(resp.read())


def list_models(base: str = DEFAULT_BASE, timeout: float = 5) -> list[str]:
    try:
        with urllib.request.urlopen(f"{base}/models", timeout=timeout) as r:
            return [m["id"] for m in json.loads(r.read())["data"]]
    except urllib.error.URLError as e:
        raise ServerError(f"can't reach {base}/models ({e}). Is LM Studio's server running?") from e


def pick_model(models: list[str], prefer: str | None, embedding: bool) -> str:
    """Use the requested model if given, else the first chat (or embedding) model the server lists."""
    if prefer:
        hits = [m for m in models if prefer.lower() in m.lower()]
        if not hits:
            raise ServerError(f"model {prefer!r} not found. Server has: {', '.join(models)}")
        return hits[0]
    is_emb = [m for m in models if "embed" in m.lower()]
    pool = is_emb if embedding else [m for m in models if m not in is_emb]
    if not pool:
        kind = "embedding" if embedding else "chat"
        raise ServerError(f"no {kind} model loaded. Server has: {', '.join(models) or 'nothing'}")
    return pool[0]


@dataclass
class ChatResult:
    text: str
    model: str
    seconds: float
    first_token_s: float | None = None
    completion_tokens: int | None = None
    prompt_tokens: int | None = None
    raw_text: str = ""

    @property
    def tokens_per_s(self) -> float | None:
        if not self.completion_tokens or self.first_token_s is None:
            return None
        gen = self.seconds - self.first_token_s
        return self.completion_tokens / gen if gen > 0 else None


@dataclass
class LocalLLM:
    model: str
    base: str = DEFAULT_BASE
    temperature: float = 0.1
    max_tokens: int = 1024
    timeout: float = 600
    extra: dict = field(default_factory=dict)
    no_think: bool = False  # ask a Qwen-style thinking model to skip (or shorten) its reasoning

    def _thinking_off(self, messages: list[dict]) -> tuple[list[dict], dict]:
        """Both switches: LM Studio's MLX engine honours neither reliably on its own (see results/v2)."""
        msgs = [dict(m) for m in messages]
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = msgs[0]["content"] + "\n/no_think"
        else:
            msgs.insert(0, {"role": "system", "content": "/no_think"})
        return msgs, {"chat_template_kwargs": {"enable_thinking": False}}

    def chat(self, messages: list[dict], on_token=None) -> ChatResult:
        """Stream a completion. on_token(str) is called per visible piece (for the live CLI)."""
        off = {}
        if self.no_think:
            messages, off = self._thinking_off(messages)
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature,
                   "max_tokens": self.max_tokens, "stream": True,
                   "stream_options": {"include_usage": True}, **off, **self.extra}
        t0 = time.perf_counter()
        first = None
        parts: list[str] = []
        usage = {}
        in_think = False
        with _post(f"{self.base}/chat/completions", payload, self.timeout, stream=True) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("error"):  # LM Studio streams failures (e.g. memory guard) as an error event
                    err = ev["error"]
                    raise ServerError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices", []):
                    delta = ch.get("delta", {})
                    piece = delta.get("content") or ""
                    if delta.get("reasoning_content") and first is None:
                        first = time.perf_counter() - t0
                    if not piece:
                        continue
                    if first is None:
                        first = time.perf_counter() - t0
                    parts.append(piece)
                    # hide <think> blocks from the live view
                    if "<think>" in piece:
                        in_think = True
                    if on_token and not in_think:
                        on_token(piece)
                    if "</think>" in piece:
                        in_think = False
        raw_text = "".join(parts)
        return ChatResult(text=THINK_RE.sub("", raw_text).strip(), model=self.model,
                          seconds=time.perf_counter() - t0, first_token_s=first,
                          completion_tokens=usage.get("completion_tokens"),
                          prompt_tokens=usage.get("prompt_tokens"), raw_text=raw_text)


@dataclass
class LocalEmbedder:
    """Embeddings from LM Studio. Nomic-style models want task prefixes, added automatically."""
    model: str
    base: str = DEFAULT_BASE
    timeout: float = 120

    @property
    def name(self) -> str:
        return self.model

    def _prefix(self, kind: str) -> str:
        m = self.model.lower()
        if "nomic" in m:
            return "search_query: " if kind == "query" else "search_document: "
        if "e5" in m:
            return "query: " if kind == "query" else "passage: "
        return ""

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        pre = self._prefix(kind)
        out = _post(f"{self.base}/embeddings", {"model": self.model, "input": [pre + t for t in texts]},
                    self.timeout)
        rows = sorted(out["data"], key=lambda d: d["index"])
        return np.array([r["embedding"] for r in rows], dtype=np.float32)
