"""Collect results/*/summary.json into results/SUMMARY.md (+ results/chart.png if matplotlib is installed)."""
import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"


def load(name):
    p = R / name / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def fmt(v, suffix="%"):
    return "–" if v is None else f"{v}{suffix}"


def main():
    lines = ["# Results", ""]
    model = next((s["model"] for s in (load(f"test_{m}") for m in ("hybrid", "closed")) if s), "?")
    emb = (load("test_hybrid") or {}).get("embed_model", "?")
    lines += [f"Chat model: `{model}` · embedding model: `{emb}` · all on-device (LM Studio).", ""]

    lines += ["## Held-out test split", "",
              "| Setup | Correct | Grounded (correct + cites the right rule) | Citation precision | "
              "Abstains when it should | False refusals | Retrieval hit | Median answer time |",
              "|---|---|---|---|---|---|---|---|"]
    names = {"closed": "No retrieval (closed book)", "bm25": "Keyword search (BM25)",
             "dense": "Embedding search", "hybrid": "Hybrid (BM25 + embeddings, RRF)"}
    rows = {}
    for m, label in names.items():
        s = load(f"test_{m}")
        if not s:
            continue
        rows[m] = s
        lines.append(f"| {label} | {fmt(s['correct'])} | {fmt(s['grounded'])} | {fmt(s['citation_precision'])} | "
                     f"{fmt(s['abstain_accuracy'])} | {fmt(s['false_refusals'])} | {fmt(s.get('retrieval_hit'))} | "
                     f"{fmt(s.get('median_seconds'), ' s')} |")
    if "hybrid" in rows:
        s = rows["hybrid"]
        lines += ["", f"By topic (hybrid): rules {fmt(s.get('correct_rules'))}, my projects {fmt(s.get('correct_project'))}. "
                  f"Speed: first token {fmt(s.get('median_first_token_s'), ' s')}, "
                  f"{fmt(s.get('median_tokens_per_s'), ' tokens/s')} (medians)."]

    lines += ["", "## Search only (all 82 questions, no LLM)", "", "| Mode | hit@3 | hit@6 | hit@10 |", "|---|---|---|---|"]
    for m in ("bm25", "dense", "hybrid"):
        vals = [load(f"retrieval_{m}_k{k}") for k in (3, 6, 10)]
        if any(vals):
            lines.append(f"| {m} | " + " | ".join(fmt(v and v["retrieval_hit"]) for v in vals) + " |")

    dev = [(k, load(f"dev_hybrid_k{k}")) for k in (3, 6, 10)]
    if any(s for _, s in dev):
        lines += ["", "## Choosing k on the dev split (hybrid)", "", "| k | Correct | Grounded | Median time |", "|---|---|---|---|"]
        for k, s in dev:
            if s:
                lines.append(f"| {k} | {fmt(s['correct'])} | {fmt(s['grounded'])} | {fmt(s.get('median_seconds'), ' s')} |")
    (R / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if not rows:
        return
    labels = [names[m].split(" (")[0] for m in rows]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    x = range(len(rows))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [rows[m]["correct"] for m in rows], w, label="Correct", color="#4C78A8")
    ax.bar([i + w / 2 for i in x], [rows[m]["grounded"] for m in rows], w, label="Correct + cites the right rule",
           color="#F58518")
    for i, m in enumerate(rows):
        ax.text(i - w / 2, rows[m]["correct"] + 1.5, f"{rows[m]['correct']:.0f}", ha="center", fontsize=8)
        ax.text(i + w / 2, rows[m]["grounded"] + 1.5, f"{rows[m]['grounded']:.0f}", ha="center", fontsize=8)
    ax.set_xticks(list(x), labels, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of answerable test questions")
    ax.set_title(f"{model} on {rows[next(iter(rows))]['n_answerable']} held-out questions", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(R / "chart.png")
    print(f"wrote {R / 'chart.png'}")


if __name__ == "__main__":
    main()
