"""Score the assistant on eval/questions.jsonl.

For each question we know which source sections hold the answer ("gold") and which facts a correct
answer must state (regexes). Unanswerable questions must get the fixed "Not in my sources." reply.

Metrics
- retrieval hit@k: a gold section is among the k chunks given to the model
- correct: every required fact appears and the model did not refuse
- grounded: correct AND cites at least one gold section
- citation precision: share of cited chunks that come from a gold section
- abstain accuracy: unanswerable questions answered with "Not in my sources."
- false refusals: answerable questions the model refused
"""
from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .answer import ask, is_abstain

EVAL_FILE = Path(__file__).resolve().parent.parent / "eval" / "questions.jsonl"


def load_questions(path: Path = EVAL_FILE, split: str | None = None) -> list[dict]:
    qs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [q for q in qs if split in (None, "all", q["split"])]


def facts_ok(text: str, facts: list[list[str]]) -> bool:
    return all(any(re.search(p, text, re.I) for p in alts) for alts in facts)


@dataclass
class Row:
    id: str
    kind: str
    split: str
    answerable: bool
    hit: bool | None
    recall: float | None
    correct: bool
    grounded: bool
    abstained: bool
    cited: list[str]
    cite_precision: float | None
    seconds: float
    first_token_s: float | None
    tokens_per_s: float | None
    answer: str = ""


def score_one(q: dict, ans, retrieved_ids: list[str]) -> Row:
    gold = set(q["gold"])
    cited = ans.cited_source_ids if ans else []
    text = ans.text if ans else ""
    abst = is_abstain(text) if ans else False
    if q["answerable"]:
        found = gold & set(retrieved_ids)
        hit, recall = bool(found), len(found) / len(gold)
        correct = bool(ans) and not abst and facts_ok(text, q["facts"])
        grounded = correct and bool(gold & set(cited))
        prec = (sum(c in gold for c in cited) / len(cited)) if cited else None
    else:
        hit = recall = prec = None
        correct = grounded = abst
    return Row(q["id"], q["kind"], q["split"], q["answerable"], hit, recall, correct, grounded, abst,
               cited, prec, ans.seconds if ans else 0.0, ans.first_token_s if ans else None,
               ans.tokens_per_s if ans else None, text)


def _pct(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(100 * sum(xs) / len(xs), 1) if xs else None


def summarize(rows: list[Row]) -> dict:
    ans = [r for r in rows if r.answerable]
    una = [r for r in rows if not r.answerable]
    out = {
        "n": len(rows), "n_answerable": len(ans), "n_unanswerable": len(una),
        "retrieval_hit": _pct([r.hit for r in ans]),
        "retrieval_recall": _pct([r.recall for r in ans]),
        "correct": _pct([r.correct for r in ans]),
        "grounded": _pct([r.grounded for r in ans]),
        "citation_precision": _pct([r.cite_precision for r in ans]),
        "abstain_accuracy": _pct([r.abstained for r in una]),
        "false_refusals": _pct([r.abstained for r in ans]),
    }
    for kind in sorted({r.kind for r in ans}):
        out[f"correct_{kind}"] = _pct([r.correct for r in ans if r.kind == kind])
    secs = [r.seconds for r in rows if r.seconds]
    if secs:
        out["median_seconds"] = round(statistics.median(secs), 2)
        ft = [r.first_token_s for r in rows if r.first_token_s]
        tps = [r.tokens_per_s for r in rows if r.tokens_per_s]
        out["median_first_token_s"] = round(statistics.median(ft), 2) if ft else None
        out["median_tokens_per_s"] = round(statistics.median(tps), 1) if tps else None
    return out


def run(questions: list[dict], index, llm=None, embedder=None, mode: str = "hybrid", k: int = 6,
        log=print) -> tuple[list[Row], dict]:
    rows = []
    for i, q in enumerate(questions, 1):
        retrieved = [] if mode == "closed" else \
            [h.chunk.source_id for h in index.search(q["question"], k=k, mode=mode, embedder=embedder)]
        a = ask(q["question"], index, llm, embedder, k=k, mode=mode) if llm else None
        r = score_one(q, a, retrieved)
        rows.append(r)
        mark = "ok " if r.correct else ("-- " if llm else ("hit" if r.hit else "   "))
        log(f"[{i:>3}/{len(questions)}] {mark} {q['id']} {q['question'][:70]}")
    summary = summarize(rows)
    if llm is None:  # retrieval-only run: answer metrics are meaningless
        summary = {k: v for k, v in summary.items() if k.startswith(("n", "retrieval"))}
    return rows, summary


def save(rows: list[Row], summary: dict, folder: Path, meta: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps({**meta, **summary, "when": time.strftime("%Y-%m-%d %H:%M")},
                                                    indent=2))
    with (folder / "answers.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(asdict(r)) + "\n")
