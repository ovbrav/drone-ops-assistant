"""Load the knowledge sources and cut them into chunks that fit in a prompt.

Three kinds of source:
- eCFR JSON (14 CFR Parts 89 and 107): one record per regulation section.
- U.S. Code JSON (49 U.S.C. 44809): one record per subsection.
- Markdown docs (READMEs of my own drone projects): split on headings.

Every chunk keeps a human-readable `ref` ("14 CFR 107.51", "drone-tracker README > Results")
so the assistant can cite it, plus a stable `source_id` used for scoring citations.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MAX_CHARS = 1500  # ~350 tokens; keeps 6 chunks well inside a small context window


@dataclass
class Chunk:
    id: str          # unique, e.g. "14 CFR 107.51#0"
    source_id: str   # what a citation is scored against, e.g. "14 CFR 107.51"
    ref: str         # shown to the user
    title: str
    kind: str        # "regulation" | "statute" | "project"
    text: str
    url: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _split_paragraphs(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Greedy-pack paragraphs into pieces of at most max_chars (a single huge paragraph is cut)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=\()", text) if p.strip()]
    pieces: list[str] = []
    cur = ""
    for p in paras:
        while len(p) > max_chars:  # very long paragraph: hard split on a sentence boundary
            cut = p.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(p[:cut].strip())
            p = p[cut:].strip()
        if cur and len(cur) + len(p) + 1 > max_chars:
            pieces.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        pieces.append(cur)
    return pieces


def _section_chunks(source_id: str, ref: str, title: str, kind: str, text: str, url: str,
                    max_chars: int) -> list[Chunk]:
    pieces = _split_paragraphs(text, max_chars)
    out = []
    for i, piece in enumerate(pieces):
        suffix = f" (part {i + 1}/{len(pieces)})" if len(pieces) > 1 else ""
        out.append(Chunk(id=f"{source_id}#{i}", source_id=source_id, ref=ref + suffix, title=title,
                         kind=kind, text=piece, url=url))
    return out


def load_ecfr(path: Path, max_chars: int = MAX_CHARS) -> list[Chunk]:
    data = json.loads(path.read_text())
    chunks: list[Chunk] = []
    for s in data["sections"]:
        sec = s["section"]
        source_id = f"14 CFR {sec}"
        title = re.sub(r"^\d+\.\d+\s*", "", s["heading"]).rstrip(".")
        url = f"https://www.ecfr.gov/current/title-14/section-{sec}"
        chunks += _section_chunks(source_id, source_id, title, "regulation",
                                  f"{source_id} {title}\n{s['text']}", url, max_chars)
    return chunks


def load_usc(path: Path, max_chars: int = MAX_CHARS) -> list[Chunk]:
    data = json.loads(path.read_text())
    chunks: list[Chunk] = []
    for s in data["sections"]:
        source_id = f"49 U.S.C. {s['section']}"
        title = s["heading"].split(") ", 1)[-1]
        chunks += _section_chunks(source_id, source_id, title, "statute",
                                  f"{s['heading']} (recreational flyers)\n{s['text']}", data["url"], max_chars)
    return chunks


def _md_sections(md: str) -> list[tuple[str, str]]:
    """Split markdown into (heading path, body) on #/##/### headings; drop images and HTML tags."""
    md = re.sub(r"<img[^>]*>|!\[[^\]]*\]\([^)]*\)", "", md)
    md = re.sub(r"```.*?```", lambda m: m.group(0) if len(m.group(0)) < 800 else "", md, flags=re.S)
    out: list[tuple[str, str]] = []
    path: list[str] = []
    body: list[str] = []

    def flush():
        text = "\n".join(body).strip()
        if text:
            out.append((" > ".join(path) if path else "Intro", text))

    in_code = False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        m = None if in_code else re.match(r"^(#{1,3})\s+(.*)", line)
        if m:
            flush()
            body = []
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
        else:
            body.append(line)
    flush()
    return out


def load_markdown(path: Path, max_chars: int = MAX_CHARS) -> list[Chunk]:
    name = path.stem  # e.g. "drone-tracker" or "drone-audio-fusion"
    repo = name.replace("-fusion", "")
    doc_label = f"{repo} README" if name == repo else f"{repo} {name.split('-')[-1].upper()}.md"
    url = f"https://github.com/ovbrav/{repo}"
    chunks: list[Chunk] = []
    for heading, body in _md_sections(path.read_text()):
        top = heading.split(" > ")[-1]
        ref = f"{doc_label} > {top}"
        text = f"[{repo} project] {heading}\n{body}"
        pieces = _split_paragraphs(text, max_chars)
        for i, piece in enumerate(pieces):
            if i and not piece.startswith("["):
                piece = f"[{repo} project] {heading} (cont.)\n{piece}"
            chunks.append(Chunk(id=f"{doc_label}#{heading}#{i}", source_id=doc_label, ref=ref,
                                title=top, kind="project", text=piece, url=url))
    return chunks


def load_corpus(data_dir: Path = DATA_DIR, max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    src = data_dir / "sources"
    if (src / "ecfr_14cfr.json").exists():
        chunks += load_ecfr(src / "ecfr_14cfr.json", max_chars)
    if (src / "usc_49_44809.json").exists():
        chunks += load_usc(src / "usc_49_44809.json", max_chars)
    for md in sorted((data_dir / "docs").glob("*.md")):
        chunks += load_markdown(md, max_chars)
    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate chunk ids: {dupes[:5]}")
    return chunks
