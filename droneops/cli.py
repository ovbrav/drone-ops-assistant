"""Command line: droneops {models,index,ask,chat,preflight,eval,sources}."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__
from .answer import ask
from .corpus import load_corpus
from .llm import DEFAULT_BASE, LocalEmbedder, LocalLLM, ServerError, list_models, pick_model
from .search import Index

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = Path(os.environ.get("DRONEOPS_INDEX", ROOT / "index"))

DIM, BOLD, RESET = ("\033[2m", "\033[1m", "\033[0m") if sys.stdout.isatty() else ("", "", "")


def _models(args) -> list[str]:
    return list_models(args.base)


def _llm(args, models=None) -> LocalLLM:
    models = models or _models(args)
    name = pick_model(models, args.model or os.environ.get("DRONEOPS_MODEL"), embedding=False)
    return LocalLLM(name, base=args.base, temperature=args.temperature, max_tokens=args.max_tokens,
                    no_think=args.no_think)


def _embedder(args, index: Index | None, models=None):
    if getattr(args, "mode", "hybrid") in ("bm25", "closed"):
        return None
    if index is not None and index.vectors is None:
        return None
    want = getattr(args, "embed_model", None) or os.environ.get("DRONEOPS_EMBED_MODEL") or \
        (index.embed_model if index is not None else None)
    models = models or _models(args)
    return LocalEmbedder(pick_model(models, want, embedding=True), base=args.base)


def _load_index() -> Index:
    if not (INDEX_DIR / "index.json").exists():
        sys.exit(f"No index at {INDEX_DIR}. Run `droneops index` first.")
    return Index.load(INDEX_DIR)


def cmd_models(args):
    for m in _models(args):
        print(m)


def cmd_sources(args):
    from collections import Counter
    chunks = load_corpus()
    print(f"{len(chunks)} chunks")
    for k, v in Counter(c.kind for c in chunks).items():
        print(f"  {k:<11} {v}")
    print(f"  sections   {len({c.source_id for c in chunks})}")


def cmd_index(args):
    chunks = load_corpus(max_chars=args.chunk_chars)
    emb = None
    if not args.no_embed:
        models = _models(args)
        emb = LocalEmbedder(pick_model(models, args.embed_model or os.environ.get("DRONEOPS_EMBED_MODEL"),
                                       embedding=True), base=args.base)
        print(f"Embedding {len(chunks)} chunks with {emb.model} ...")
    idx = Index.build(chunks, emb)
    idx.save(INDEX_DIR)
    print(f"Saved {len(chunks)} chunks to {INDEX_DIR}" + (" (keyword search only)" if emb is None else ""))


def _print_answer(a, streamed: bool):
    if not streamed:
        print(a.text)
    print()
    for n in a.cited:
        c = a.hits[n - 1].chunk
        print(f"{DIM}  [{n}] {c.ref}: {c.title}  {c.url}{RESET}")
    if not a.cited and not a.abstained:
        print(f"{DIM}  (no citations){RESET}")
    stats = [f"{a.seconds:.1f}s"]
    if a.first_token_s:
        stats.append(f"first token {a.first_token_s:.2f}s")
    if a.tokens_per_s:
        stats.append(f"{a.tokens_per_s:.0f} tok/s")
    print(f"{DIM}  {' · '.join(stats)}{RESET}")


def cmd_ask(args):
    index = None if args.mode == "closed" else _load_index()
    models = _models(args)
    llm = _llm(args, models)
    emb = _embedder(args, index, models)
    question = " ".join(args.question)
    if args.show_sources and index is not None:
        for h in index.search(question, k=args.k, mode=args.mode, embedder=emb):
            print(f"{DIM}  retrieved [{h.rank + 1}] {h.chunk.ref}{RESET}")
    print(f"{BOLD}Q: {question}{RESET}\n")
    a = ask(question, index, llm, emb, k=args.k, mode=args.mode,
            on_token=lambda t: print(t, end="", flush=True))
    print()
    _print_answer(a, streamed=True)


def cmd_chat(args):
    index = _load_index()
    models = _models(args)
    llm = _llm(args, models)
    emb = _embedder(args, index, models)
    print(f"droneops chat · {llm.model} · {args.mode} search · runs locally. Ctrl-D to quit.\n")
    history: list[dict] = []
    while True:
        try:
            q = input(f"{BOLD}you> {RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            continue
        print()
        a = ask(q, index, llm, emb, k=args.k, mode=args.mode, history=history[-4:],
                on_token=lambda t: print(t, end="", flush=True))
        print()
        _print_answer(a, streamed=True)
        print()
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": a.text}]


def cmd_preflight(args):
    from .preflight import Mission, briefing_messages, check, render
    m = Mission.from_toml(Path(args.mission))
    findings = check(m)
    print(render(m, findings))
    if args.brief:
        index = _load_index()
        models = _models(args)
        llm = _llm(args, models)
        wanted = []
        for f in findings:
            if f.status in ("FAIL", "WARN") and f.source_id not in wanted:
                wanted.append(f.source_id)
        from .search import Hit
        hits = []
        for sid in wanted[: args.k]:  # the exact rule text behind each problem, all parts of it
            hits += [Hit(c, 0.0, len(hits)) for c in index.chunks if c.source_id == sid][:2]
        print(f"\n{BOLD}Briefing ({llm.model}){RESET}\n")
        res = llm.chat(briefing_messages(m, findings, hits), on_token=lambda t: print(t, end="", flush=True))
        print()
        for i, h in enumerate(hits, 1):
            print(f"{DIM}  [{i}] {h.chunk.ref}: {h.chunk.title}{RESET}")
        print(f"{DIM}  {res.seconds:.1f}s{RESET}")


def cmd_eval(args):
    from .evaluate import load_questions, run, save
    qs = load_questions(split=args.split)
    if args.limit:
        qs = qs[: args.limit]
    index = None if args.mode == "closed" else _load_index()
    if args.retrieval_only:
        llm = None
        emb = None if args.mode == "bm25" else _embedder(args, index)
    else:
        models = _models(args)
        llm = _llm(args, models)
        emb = _embedder(args, index, models)
    if index is None:
        index = Index([])
    rows, summary = run(qs, index, llm, emb, mode=args.mode, k=args.k)
    meta = {"split": args.split, "mode": args.mode, "k": args.k, "model": llm.model if llm else None,
            "embed_model": emb.name if emb else None}
    print()
    for key, val in summary.items():
        print(f"  {key:<22} {val}")
    if args.out:
        save(rows, summary, Path(args.out), meta)
        print(f"\nSaved to {args.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="droneops", description="Local drone-ops assistant: FAA rules + "
                                "project docs, answered with citations by a model running on your machine.")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--base", default=DEFAULT_BASE, help="OpenAI-compatible server (default: LM Studio)")
    p.add_argument("--model", help="chat model id (substring ok); default: first loaded chat model")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--no-think", action="store_true",
                   help="ask a thinking model (Qwen) to skip its reasoning: /no_think + enable_thinking=false")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="list models the local server has").set_defaults(fn=cmd_models)
    sub.add_parser("sources", help="show what the knowledge base contains").set_defaults(fn=cmd_sources)

    s = sub.add_parser("index", help="chunk + embed the sources")
    s.add_argument("--embed-model")
    s.add_argument("--no-embed", action="store_true", help="keyword search only (no embedding server needed)")
    s.add_argument("--chunk-chars", type=int, default=1500)
    s.set_defaults(fn=cmd_index)

    def search_opts(s):
        s.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "dense", "closed"])
        s.add_argument("-k", type=int, default=6, help="chunks given to the model")
        s.add_argument("--embed-model")

    s = sub.add_parser("ask", help="ask one question")
    s.add_argument("question", nargs="+")
    s.add_argument("--show-sources", action="store_true")
    search_opts(s)
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser("chat", help="interactive chat")
    search_opts(s)
    s.set_defaults(fn=cmd_chat)

    s = sub.add_parser("preflight", help="check a mission plan (TOML) against Part 107 + Remote ID")
    s.add_argument("mission")
    s.add_argument("--brief", action="store_true", help="also write an LLM briefing with citations")
    search_opts(s)
    s.set_defaults(fn=cmd_preflight)

    s = sub.add_parser("eval", help="score against eval/questions.jsonl")
    s.add_argument("--split", default="test", choices=["dev", "test", "all"])
    s.add_argument("--retrieval-only", action="store_true", help="score search only, no LLM")
    s.add_argument("--limit", type=int)
    s.add_argument("--out", help="folder for summary.json + answers.jsonl")
    search_opts(s)
    s.set_defaults(fn=cmd_eval)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except ServerError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
