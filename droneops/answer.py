"""Turn retrieved chunks into a grounded, cited answer.

The model sees numbered sources and must cite them as [1], [2]. If the sources don't answer
the question it must say so with a fixed phrase, which the evaluation checks for.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .search import Hit

ABSTAIN = "Not in my sources."

SYSTEM = f"""You are a drone operations assistant for a US small-drone pilot. You answer questions
about FAA drone rules (14 CFR Part 107, Part 89 Remote ID, and 49 U.S.C. 44809 for recreational
flyers) and about the pilot's own drone projects.

Rules:
- Use ONLY the numbered sources below. Do not use outside knowledge.
- After each claim, cite the source number in square brackets, like [2]. Cite only sources that
  actually support the claim.
- Quote numbers (feet, miles, knots, days, percentages) exactly as the source gives them.
- If the sources do not contain the answer, reply with exactly: {ABSTAIN}
- Part 107 is for commercial and certificated pilots; 44809 is for recreational flyers. Say which
  one applies if it matters.
- Be brief: 1 to 5 sentences, plain language. No preamble."""

CLOSED_BOOK_SYSTEM = f"""You are a drone operations assistant for a US small-drone pilot. Answer the
question about FAA drone rules or the pilot's projects from your own knowledge in 1 to 5 sentences.
Quote exact numbers. If you don't know, reply with exactly: {ABSTAIN}"""

CITE_RE = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")


def format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i + 1}] {h.chunk.ref}: {h.chunk.title}\n{h.chunk.text}" for i, h in enumerate(hits))


def build_messages(question: str, hits: list[Hit] | None, history: list[dict] | None = None) -> list[dict]:
    if hits is None:  # closed-book baseline: no retrieval at all
        return [{"role": "system", "content": CLOSED_BOOK_SYSTEM}, {"role": "user", "content": question}]
    msgs = [{"role": "system", "content": SYSTEM}]
    msgs += history or []
    msgs.append({"role": "user", "content": f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}"})
    return msgs


def parse_citations(text: str, n_sources: int) -> list[int]:
    """Return 1-based source numbers cited in the text, in order, deduplicated, valid only."""
    out: list[int] = []
    for m in CITE_RE.finditer(text):
        for part in re.split(r"\s*,\s*", m.group(1)):
            if re.search(r"[–-]", part):
                a, b = (int(x) for x in re.split(r"\s*[–-]\s*", part))
                nums = range(a, b + 1) if 0 < b - a < 10 else []
            else:
                nums = [int(part)]
            for n in nums:
                if 1 <= n <= n_sources and n not in out:
                    out.append(n)
    return out


def is_abstain(text: str) -> bool:
    t = text.strip().lower()
    return t.startswith(ABSTAIN.lower().rstrip(".")) or t in {"not in my sources", "i don't know."}


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    cited: list[int] = field(default_factory=list)
    seconds: float = 0.0
    first_token_s: float | None = None
    tokens_per_s: float | None = None

    @property
    def cited_refs(self) -> list[str]:
        return [self.hits[n - 1].chunk.ref for n in self.cited]

    @property
    def cited_source_ids(self) -> list[str]:
        return [self.hits[n - 1].chunk.source_id for n in self.cited]

    @property
    def abstained(self) -> bool:
        return is_abstain(self.text)

    def render(self) -> str:
        lines = [self.text, ""]
        for n in self.cited:
            c = self.hits[n - 1].chunk
            lines.append(f"  [{n}] {c.ref}  {c.url}")
        return "\n".join(lines).rstrip()


def ask(question: str, index, llm, embedder=None, k: int = 6, mode: str = "hybrid",
        history: list[dict] | None = None, on_token=None) -> Answer:
    if mode == "closed":
        hits: list[Hit] = []
        msgs = build_messages(question, None)
    else:
        hits = index.search(question, k=k, mode=mode, embedder=embedder)
        msgs = build_messages(question, hits, history)
    res = llm.chat(msgs, on_token=on_token)
    return Answer(question, res.text, hits, parse_citations(res.text, len(hits)), res.seconds,
                  res.first_token_s, res.tokens_per_s)
