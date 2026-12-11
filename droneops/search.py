"""Retrieval: keyword search (BM25), meaning search (embeddings), and a hybrid of both.

BM25 is written out in plain Python so it is easy to read and test. The embedding side
calls any OpenAI-compatible /v1/embeddings server (LM Studio on the Mac). Hybrid search
merges the two ranked lists with reciprocal rank fusion (RRF): a chunk scores
1 / (60 + rank) in each list, and the scores are added.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .corpus import Chunk

STOP = set("""a an and are as at be by can do does for from has have how i if in is it its may
must my of on or that the their there this to was what when where which who will with without
you your under any not no than then these those other such only after before""".split())

# Expand a few drone words people use that the regulations never use.
SYNONYMS = {
    "drone": ["unmanned", "aircraft", "uas"],
    "drones": ["unmanned", "aircraft", "uas"],
    "height": ["altitude"],
    "high": ["altitude"],
    "license": ["certificate"],
    "licence": ["certificate"],
    "people": ["human", "beings"],
    "crowd": ["assemblies", "human", "beings"],
    "hobby": ["recreational"],
    "fun": ["recreational"],
    "dark": ["night"],
    "sunset": ["twilight", "night"],
    "fast": ["groundspeed"],
    "speed": ["groundspeed"],
    "car": ["vehicle"],
    "truck": ["vehicle"],
    "boat": ["vehicle"],
    "airport": ["airport", "airspace", "class"],
    "beacon": ["broadcast", "module"],
    "rid": ["remote", "identification"],
    "crash": ["accident", "injury", "damage"],
    "accident": ["injury", "damage", "report"],
}


def tokenize(text: str, expand: bool = False) -> list[str]:
    toks = [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if t not in STOP]
    if expand:
        toks = toks + [s for t in toks for s in SYNONYMS.get(t, [])]
    return toks


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query, expand=True)
        out = np.zeros(len(self.tfs))
        for i, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out[i] = s
        return out


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], kind: str) -> np.ndarray: ...  # kind: "query" | "document"


class HashEmbedder:
    """Deterministic stand-in for tests and for machines without an embedding server."""

    name = "hash-256"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t, expand=kind == "query"):
                h = int.from_bytes(tok.encode()[:8].ljust(8, b"\0"), "little") * 2654435761 + len(tok)
                out[i, h % self.dim] += 1.0
        return _normalize(out)


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(n, 1e-9)


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    score: dict[int, float] = {}
    for ranking in rankings:
        for r, idx in enumerate(ranking):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + r + 1)
    return sorted(score, key=lambda i: (-score[i], i))


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class Index:
    """Chunks + BM25 + (optional) embedding matrix. Saved as index.json + vectors.npy."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray | None = None, embed_model: str = ""):
        self.chunks = chunks
        self.vectors = None if vectors is None else _normalize(vectors.astype(np.float32))
        self.embed_model = embed_model
        self.bm25 = BM25([c.text for c in chunks])

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder | None = None, batch: int = 32) -> "Index":
        if embedder is None:
            return cls(chunks)
        parts = [embedder.embed([c.text for c in chunks[i:i + batch]], "document")
                 for i in range(0, len(chunks), batch)]
        return cls(chunks, np.vstack(parts), embedder.name)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"embed_model": self.embed_model, "chunks": [c.to_dict() for c in self.chunks]}
        (folder / "index.json").write_text(json.dumps(meta, ensure_ascii=False))
        if self.vectors is not None:
            np.save(folder / "vectors.npy", self.vectors)

    @classmethod
    def load(cls, folder: Path) -> "Index":
        meta = json.loads((folder / "index.json").read_text())
        vec_path = folder / "vectors.npy"
        vectors = np.load(vec_path) if vec_path.exists() else None
        return cls([Chunk(**c) for c in meta["chunks"]], vectors, meta.get("embed_model", ""))

    def _bm25_rank(self, query: str, n: int) -> list[int]:
        s = self.bm25.scores(query)
        return [int(i) for i in np.argsort(-s, kind="stable")[:n] if s[i] > 0]

    def _dense_rank(self, query: str, embedder: Embedder, n: int) -> list[int]:
        if self.vectors is None:
            raise ValueError("this index has no embeddings; rebuild it with an embedding model")
        q = _normalize(embedder.embed([query], "query"))[0]
        s = self.vectors @ q
        return [int(i) for i in np.argsort(-s, kind="stable")[:n]]

    def search(self, query: str, k: int = 6, mode: str = "hybrid", embedder: Embedder | None = None,
               pool: int = 30) -> list[Hit]:
        if mode == "bm25":
            order = self._bm25_rank(query, k)
        elif mode == "dense":
            order = self._dense_rank(query, embedder, k)
        elif mode == "hybrid":
            if embedder is None or self.vectors is None:
                order = self._bm25_rank(query, k)
            else:
                order = rrf([self._bm25_rank(query, pool), self._dense_rank(query, embedder, pool)])
        else:
            raise ValueError(f"unknown search mode {mode!r}")
        return [Hit(self.chunks[i], 0.0, r) for r, i in enumerate(order[:k])]
