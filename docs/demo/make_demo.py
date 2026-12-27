"""Draw docs/demo/before-after.gif from the measured speeds in results/p1000-olmoe-2.

    python docs/demo/make_demo.py        (needs Pillow)

It replays measured generation speeds: every square is one token, and the squares appear at the
recorded speed. It is not a screen recording.
"""

import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parents[2]
LANES = [
    ("auto-fit", "llama.cpp, default settings", "#8b949e"),
    ("auto-fit-margin128", "llama.cpp, tuned by hand (-fitt 128)", "#58a6ff"),
    ("planner-pick", "microLLM, settings chosen for you", "#3fb950"),
]
TOKENS, COLUMNS, FPS = 200, 50, 12.5  # GIF frames last a multiple of 10 ms
WIDTH, HEIGHT = 900, 500
SQUARE, STEP, LEFT = 13, 16.4, 40
INK, MUTED, BACK, EMPTY = "#e6edf3", "#8b949e", "#0d1117", "#1c2128"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(f"DejaVuSans{'-Bold' * bold}.ttf", size)


def speeds() -> dict[str, float]:
    found = {}
    for line in (ROOT / "results/p1000-olmoe-2/baselines.jsonl").read_text("utf-8").splitlines():
        r = json.loads(line)
        if r["status"] == "ok":
            found[r["label"]] = mean(t["predicted_per_second"] for t in r["timings"])
    return found


def frame(seconds: float, tps: dict[str, float]) -> Image.Image:
    im = Image.new("RGB", (WIDTH, HEIGHT), BACK)
    d = ImageDraw.Draw(im)
    d.text((LEFT, 22), "Same model, same laptop, same 4 GB GPU", INK, font(24, True))
    d.text(
        (LEFT, 56), f"Each square is one token of the answer.   {seconds:4.1f} s", MUTED, font(15)
    )
    for i, (key, label, color) in enumerate(LANES):
        top = 98 + i * 118
        done = min(TOKENS, int(seconds * tps[key]))
        d.text((LEFT, top), label, INK, font(17))
        d.text((WIDTH - LEFT, top - 3), f"{tps[key]:.1f} tokens/s", color, font(20, True), "ra")
        for n in range(TOKENS):
            x, y = LEFT + (n % COLUMNS) * STEP, top + 30 + (n // COLUMNS) * STEP
            d.rectangle((x, y, x + SQUARE, y + SQUARE), fill=color if n < done else EMPTY)
    note = "Replay of measured speeds, not a screen recording."
    note += " OLMoE-1B-7B Q4_K_M, Quadro P1000, means of 3."
    d.text((LEFT, HEIGHT - 36), note, MUTED, font(13))
    return im


def main() -> None:
    tps = speeds()
    end = TOKENS / min(tps[k] for k, *_ in LANES)
    frames = [frame(n / FPS, tps) for n in range(int(end * FPS) + 2)]
    last = frame(end + 0.01, tps)
    palette = last.quantize(32)
    small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in [*frames, last]]
    time = [round(1000 / FPS)] * len(frames) + [4000]
    out = Path(__file__).with_name("before-after.gif")
    small[0].save(out, save_all=True, append_images=small[1:], duration=time, loop=0)
    print(out, f"{out.stat().st_size / 1e3:.0f} kB", tps)


if __name__ == "__main__":
    main()
