"""Collect results/**/summary.json into results/SUMMARY.md (+ results/chart.png if matplotlib is installed).

v1 = results/test_*   (thinking on, 1024-token cap)
v2 = results/v2/test_* (settings re-chosen on dev: see results/v2/dev_*)
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
NAMES = {"closed": "No retrieval (closed book)", "bm25": "Keyword search (BM25)",
         "dense": "Embedding search", "hybrid": "Hybrid (BM25 + embeddings, RRF)"}
V1_SETTING = "thinking on, max 1024 tokens"
V2_SETTING = "`--no-think`, max 3072 tokens"
V2_DEV = {"dev_think3072": "thinking on, max 3072 tokens", "dev_nothink": V2_SETTING}


def load(name):
    p = R / name / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def fmt(v, suffix="%"):
    return "–" if v is None else f"{v}{suffix}"


def test_table(prefix):
    lines = ["| Setup | Correct | Grounded (correct + cites the right rule) | Citation precision | "
             "Abstains when it should | False refusals | Retrieval hit | Median answer time |",
             "|---|---|---|---|---|---|---|---|"]
    rows = {}
    for m, label in NAMES.items():
        s = load(f"{prefix}test_{m}")
        if not s:
            continue
        rows[m] = s
        lines.append(f"| {label} | {fmt(s['correct'])} | {fmt(s['grounded'])} | {fmt(s['citation_precision'])} | "
                     f"{fmt(s['abstain_accuracy'])} | {fmt(s['false_refusals'])} | {fmt(s.get('retrieval_hit'))} | "
                     f"{fmt(s.get('median_seconds'), ' s')} |")
    if "hybrid" in rows:
        s = rows["hybrid"]
        lines += ["", f"By topic (hybrid): rules {fmt(s.get('correct_rules'))}, my projects "
                  f"{fmt(s.get('correct_project'))}. Speed: first token {fmt(s.get('median_first_token_s'), ' s')}, "
                  f"{fmt(s.get('median_tokens_per_s'), ' tokens/s')} (medians)."]
    return lines, rows


def main():
    lines = ["# Results", ""]
    model = next((s["model"] for s in (load(f"{p}test_{m}") for p in ("v2/", "") for m in ("hybrid", "closed"))
                  if s), "?")
    emb = (load("v2/test_hybrid") or load("test_hybrid") or {}).get("embed_model", "?")
    lines += [f"Chat model: `{model}` · embedding model: `{emb}` · all on-device (LM Studio). k = 6 chunks.", ""]

    t2, rows2 = test_table("v2/")
    if rows2:
        lines += [f"## v2: held-out test split ({V2_SETTING})", "",
                  "v2 settings were chosen on dev only, but v1's test answers had been read before v2, "
                  "so v2 is not a fully blind result.", ""] + t2 + [""]
    t1, rows1 = test_table("")
    lines += [f"## v1: held-out test split ({V1_SETTING})", ""] + t1

    if rows1 and rows2:
        lines += ["", "## v1 vs v2 (test, grounded)", "", "| Setup | v1 | v2 | v1 median time | v2 median time |",
                  "|---|---|---|---|---|"]
        for m in NAMES:
            a, b = rows1.get(m), rows2.get(m)
            if a and b:
                lines.append(f"| {NAMES[m]} | {fmt(a['grounded'])} | {fmt(b['grounded'])} | "
                             f"{fmt(a.get('median_seconds'), ' s')} | {fmt(b.get('median_seconds'), ' s')} |")

    lines += ["", "## Search only (all 82 questions, no LLM)", "", "| Mode | hit@3 | hit@6 | hit@10 |", "|---|---|---|---|"]
    for m in ("bm25", "dense", "hybrid"):
        vals = [load(f"retrieval_{m}_k{k}") for k in (3, 6, 10)]
        if any(vals):
            lines.append(f"| {m} | " + " | ".join(fmt(v and v["retrieval_hit"]) for v in vals) + " |")

    dev = [(k, load(f"dev_hybrid_k{k}")) for k in (3, 6, 10)]
    if any(s for _, s in dev):
        lines += ["", f"## v1: choosing k on the dev split (hybrid, {V1_SETTING})", "",
                  "| k | Correct | Grounded | Median time |", "|---|---|---|---|"]
        for k, s in dev:
            if s:
                lines.append(f"| {k} | {fmt(s['correct'])} | {fmt(s['grounded'])} | {fmt(s.get('median_seconds'), ' s')} |")
    dev2 = [(label, load(f"v2/{d}")) for d, label in V2_DEV.items()]
    if any(s for _, s in dev2):
        lines += ["", "## v2: choosing the thinking setting on the dev split (hybrid, k = 6)", "",
                  "Ties on grounded go to the faster median time.", "",
                  "| Setting | Correct | Grounded | Citation precision | Median time |", "|---|---|---|---|---|"]
        for label, s in dev2:
            if s:
                lines.append(f"| {label} | {fmt(s['correct'])} | {fmt(s['grounded'])} | "
                             f"{fmt(s['citation_precision'])} | {fmt(s.get('median_seconds'), ' s')} |")
    (R / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    chart(model, rows1, rows2)


def chart(model, rows1, rows2):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    modes = [m for m in NAMES if m in rows1 or m in rows2]
    if not modes:
        return
    series = [(f"v1 ({V1_SETTING})", rows1, "#9DB4CF"), (f"v2 ({V2_SETTING.replace('`', '')})", rows2, "#F58518")]
    series = [s for s in series if s[1]]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    w = 0.8 / len(series)
    for j, (label, rows, color) in enumerate(series):
        xs = [i + (j - (len(series) - 1) / 2) * w for i in range(len(modes))]
        vals = [rows[m]["grounded"] if m in rows else 0 for m in modes]
        ax.bar(xs, vals, w, label=label, color=color)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(modes)), [NAMES[m].split(" (")[0] for m in modes], fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% grounded (correct + right citation)")
    n = (rows2 or rows1)[modes[0]]["n_answerable"]
    ax.set_title(f"{model}, k = 6, {n} answerable held-out test questions", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(R / "chart.png")
    print(f"wrote {R / 'chart.png'}")


if __name__ == "__main__":
    main()
