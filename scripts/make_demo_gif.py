"""Record docs/demo.gif from REAL runs against the local model (LM Studio must be running).

    pip install pillow
    python scripts/make_demo_gif.py --model qwen

Each answer is streamed from the model; the GIF replays the tokens at their real timing
(capped, so long pauses don't bore the viewer). The speed shown is the real speed.
"""
import argparse
import io
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from droneops.answer import ask  # noqa: E402
from droneops.llm import LocalEmbedder, LocalLLM, list_models, pick_model  # noqa: E402
from droneops.preflight import Mission, check, render  # noqa: E402
from droneops.search import Index  # noqa: E402

W, H, PAD, FS = 1100, 640, 18, 17
BG, FG, DIM, GREEN, YELLOW, RED, CYAN = "#0f1419", "#e6e1cf", "#6c7680", "#a6e22e", "#e6c07b", "#f07178", "#66d9ef"
QUESTIONS = [
    "Can I fly my drone at night under Part 107?",
    "Does a recreational flyer need authorization in Class B airspace?",
    "What false alarm rate does my drone detector have now?",
    "How much does it cost to register a drone?",
]


def font():
    for p in ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/SFNSMono.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, FS)
    return ImageFont.load_default()


F = font()
CW = F.getbbox("M")[2]
COLS = (W - 2 * PAD) // CW
ROWS = (H - 2 * PAD) // (FS + 5)


def wrap(text):
    """Wrap to the terminal width; continuation lines keep the color of their first line."""
    out = []
    for line in text.split("\n"):
        col = color(line)
        while len(line) > COLS:
            cut = line.rfind(" ", 0, COLS)
            cut = cut if cut > COLS // 2 else COLS
            out.append((line[:cut], col))
            line = "      " + line[cut:].lstrip()
        out.append((line, col))
    return out


def color(line):
    s = line.strip()
    if s.startswith("$"):
        return CYAN
    if "[FAIL]" in s or "NO-GO" in s:
        return RED
    if "[warn]" in s:
        return YELLOW
    if "[ok" in s or "-> GO" in s:
        return GREEN
    if s.startswith("[") and ("CFR" in s or "README" in s or "U.S.C." in s or "FUSION" in s) \
            or s.startswith("·") or s.startswith("[info]"):
        return DIM
    return FG


def frame(text, title):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 26], fill="#1c232b")
    for i, c in enumerate(["#ff5f56", "#ffbd2e", "#27c93f"]):
        d.ellipse([12 + i * 20, 8, 24 + i * 20, 20], fill=c)
    d.text((W // 2 - CW * len(title) // 2, 5), title, font=F, fill=DIM)
    lines = wrap(text)[-(ROWS - 1):]
    y = 26 + PAD // 2
    for line, col in lines:
        d.text((PAD, y), line, font=F, fill=col)
        y += FS + 5
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--embed-model")
    ap.add_argument("--out", default=str(ROOT / "docs" / "demo.gif"))
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--no-think", action="store_true", help="same as droneops --no-think")
    args = ap.parse_args()
    models = list_models()
    llm = LocalLLM(pick_model(models, args.model, embedding=False), max_tokens=args.max_tokens, no_think=args.no_think)
    idx = Index.load(ROOT / "index")
    emb = LocalEmbedder(pick_model(models, args.embed_model or idx.embed_model, embedding=True)) \
        if idx.vectors is not None else None
    title = f"droneops · {llm.model} · fully local (LM Studio)"

    events = []  # (seconds_into_gif, full_text)
    screen = ""
    t = 0.0

    def emit(dt=0.0):
        nonlocal t
        t += dt
        events.append((t, screen))

    def type_cmd(cmd):
        nonlocal screen
        screen += "$ "
        emit(0.4)
        for ch in cmd:
            screen += ch
            emit(0.025)
        screen += "\n\n"
        emit(0.3)

    for q in QUESTIONS:
        type_cmd(f'droneops ask "{q}"')
        stamps = []
        t0 = time.perf_counter()
        a = ask(q, idx, llm, emb, k=6, on_token=lambda tok: stamps.append((time.perf_counter() - t0, tok)))
        last = 0.0
        for when, tok in stamps:
            screen += tok
            emit(min(when - last, 0.6))
            last = when
        screen = screen.rstrip() + "\n"
        for n in a.cited:
            c = a.hits[n - 1].chunk
            screen += f"  [{n}] {c.ref}: {c.title}\n"
        tps = f" · {a.tokens_per_s:.0f} tok/s" if a.tokens_per_s else ""
        screen += f"  · {a.seconds:.1f}s on-device{tps}\n\n"
        emit(2.2)
        screen = ""  # clear between questions

    type_cmd("droneops preflight examples/night_event.toml")
    m = Mission.from_toml(ROOT / "examples" / "night_event.toml")
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(render(m, check(m)))
    for line in buf.getvalue().splitlines():
        line = line.replace("Last knowledge test or recurrent training was", "Training was")
        screen += line + "\n"
        emit(0.12)
    emit(4.0)

    # Sample at 10 fps
    frames, durs = [], []
    for i, (when, text) in enumerate(events):
        nxt = events[i + 1][0] if i + 1 < len(events) else when + 3
        dur = max(nxt - when, 0)
        if frames and dur < 0.1 and i + 1 < len(events):
            continue  # merge tiny steps; the next frame will include this text
        frames.append(frame(text, title))
        durs.append(max(int(dur * 1000), 60))
    Path(args.out).parent.mkdir(exist_ok=True)
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=32) for f in frames]
    pal[0].save(args.out, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True)
    print(f"wrote {args.out}: {len(frames)} frames, {sum(durs) / 1000:.0f}s")


if __name__ == "__main__":
    main()
