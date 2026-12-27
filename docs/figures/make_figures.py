"""Draw the README charts from the measured results, for light and dark pages.

    python docs/figures/make_figures.py

architecture.svg is drawn separately.
"""

import json
from html import escape
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
RESULTS = HERE.parents[1] / "results"
MODES = {
    "light": dict(back="#ffffff", ink="#191919", muted="#666666", line="#e4e4e4",
                  main="#257de0", other="#b4b9c1", bad="#f47230"),
    "dark": dict(back="#0d1117", ink="#efefef", muted="#9c9c9c", line="#30363d",
                 main="#338ced", other="#5b626c", bad="#e76624"),
}  # fmt: skip
WIDTH = 860
BOLD = 'font-weight="600"'


def rows(path: str) -> list[dict]:
    return [json.loads(x) for x in (RESULTS / path).read_text("utf-8").splitlines()]


def text(x: float, y: float, s: str, color: str, size: int = 15, more: str = "") -> str:
    return f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" {more}>{escape(s)}</text>'


def page(name: str, height: int, alt: str, draw) -> None:
    for mode, c in MODES.items():
        body = "\n".join(draw(c))
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" role="img" '
            f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">\n'
            f"<title>{escape(alt)}</title>\n"
            f'<rect width="{WIDTH}" height="{height}" rx="8" fill="{c["back"]}"/>\n{body}\n</svg>\n'
        )
        (HERE / f"{name}-{mode}.svg").write_text(svg, "utf-8")


def sweet_spot(c: dict) -> list[str]:
    """One sweep of one file with an f16 cache; only the number of expert layers in RAM changes."""
    points = []
    for r in rows("p1000-olmoe/sweep.jsonl"):
        if r["config"]["kv_type"] == "f16":
            speed = next(x["avg_ts"] for x in r["raw"] if x["n_gen"])
            points.append((16 - r["config"]["cpu_moe_layers"], speed, r["spilled"]))
    points.sort()
    best = max(points, key=lambda p: p[1])
    base, scale, step, left = 330, 6.6, 156, 84
    out = [
        text(40, 40, "Too much on the GPU is worse than too little", c["ink"], 20, BOLD),
        text(40, 64, "Tokens per second, by how many of the model's 16 expert layers are on "
             "the GPU", c["muted"]),
        f'<line x1="40" x2="{WIDTH - 40}" y1="{base}" y2="{base}" stroke="{c["line"]}"/>',
    ]  # fmt: skip
    for i, (layers, speed, spilled) in enumerate(points):
        x, h = left + i * step, speed * scale
        color = c["bad"] if spilled else c["main"] if speed == best[1] else c["other"]
        out.append(
            f'<path d="M{x} {base}v{-(h - 4):.1f}q0-4 4-4h40q4 0 4 4v{h - 4:.1f}z" fill="{color}"/>'
        )
        mid = 'text-anchor="middle"'
        out.append(text(x + 24, base - h - 10, f"{speed:.1f}", c["ink"], 18, f"{mid} {BOLD}"))
        out.append(text(x + 24, base + 24, f"{layers} of 16", c["ink"], 15, mid))
        note = "GPU memory overflows" if spilled else "fastest of these" if speed == best[1] else ""
        out.append(text(x + 24, base + 44, note, c["muted"], 13, mid))
    out.append(
        text(40, 402, "OLMoE-1B-7B Q4_K_M (4.2 GB), Quadro P1000 with 4 GB, 3,648 tokens of "
             "context, Windows 11, mean of 3 runs", c["muted"], 13)
    )  # fmt: skip
    return out


def speeds(c: dict) -> list[str]:
    setups = [("planner-pick", "microLLM"), ("auto-fit-margin128", "llama.cpp, tuned by hand"),
              ("auto-fit", "llama.cpp defaults")]  # fmt: skip
    models = [
        ("p1000-olmoe-2", "OLMoE-1B-7B Q4_K_M"),
        ("p1000-granite", "Granite 4.0 H Tiny Q4_K_M"),
    ]
    title = "Faster than the defaults, close to careful hand tuning"
    out = [text(40, 40, title, c["ink"], 20, BOLD),
           text(40, 64, "Tokens per second, mean of 3 runs; the thin line is the range",
                c["muted"])]  # fmt: skip
    y, left, scale = 102, 236, 18.6
    for folder, model in models:
        runs = {r["label"]: [t["predicted_per_second"] for t in r["timings"]]
                for r in rows(f"{folder}/baselines.jsonl")}  # fmt: skip
        out.append(text(40, y, model, c["ink"], 15, BOLD))
        for key, label in setups:
            y += 32
            v, w = runs[key], mean(runs[key]) * scale
            color = c["main"] if key == "planner-pick" else c["other"]
            out.append(text(40, y, label, c["ink"]))
            out.append(f'<path d="M{left} {y - 16}h{w - 4:.1f}q4 0 4 4v14q0 4-4 4h{-(w - 4):.1f}z" '
                       f'fill="{color}"/>')  # fmt: skip
            a, b = left + min(v) * scale, left + max(v) * scale
            out.append(f'<line x1="{a:.1f}" x2="{b:.1f}" y1="{y - 5}" y2="{y - 5}" '
                       f'stroke="{c["ink"]}" stroke-width="1.5"/>')  # fmt: skip
            out.append(text(b + 10, y, f"{mean(v):.1f}", c["ink"], 16, BOLD))
        y += 50
    out.append(text(40, y - 6, "Quadro P1000 with 4 GB, 3,072 tokens of context, llama-server, "
                    "26 December 2026", c["muted"], 13))  # fmt: skip
    return out


def long_context(c: dict) -> list[str]:
    """The fastest measured setting with an f16 and with a q8_0 cache, test 2."""
    data = json.loads((RESULTS / "p1000-kv-report/summary.json").read_text("utf-8"))
    out = [text(40, 40, "Compress the conversation memory only when it no longer fits", c["ink"],
                20, BOLD),
           text(40, 64, "Writing speed in tokens per second, best split for each cache format",
                c["muted"])]  # fmt: skip
    for x, color, label in ((40, c["other"], "uncompressed (f16)"), (210, c["main"], "q8_0")):
        out.append(f'<rect x="{x}" y="80" width="14" height="14" rx="3" fill="{color}"/>')
        out.append(text(x + 22, 92, label, c["ink"], 14))
    y, left, scale = 130, 330, 30
    for r in data:
        name = r["model"].removeprefix("Qwen_").removesuffix("-Q4_K_M")
        fits = r["best"]["f16"]["place"][0] == 37
        out.append(text(40, y + 14, f"{name}, {r['ctx']:,} tokens", c["ink"], 15, BOLD))
        why = "all layers fit on the GPU" if fits else "f16 pushes more layers into RAM"
        out.append(text(40, y + 33, why, c["muted"], 13))
        for i, (kv, color) in enumerate((("f16", c["other"]), ("q8_0", c["main"]))):
            v, top = r["best"][kv]["tps"], y + i * 20
            out.append(f'<path d="M{left} {top}h{v * scale - 4:.1f}q4 0 4 4v10q0 4-4 4'
                       f'h{-(v * scale - 4):.1f}z" fill="{color}"/>')  # fmt: skip
            out.append(text(left + v * scale + 8, top + 14, f"{v:.1f}", c["ink"], 15, BOLD))
        y += 60
    note = ("Quadro P1000 with 4 GB, context almost full, median of 6 runs, December 2026. "
            "q8_0 lost less than 0.001 nats per token.")  # fmt: skip
    out.append(text(40, y + 10, note, c["muted"], 13))
    return out


def main() -> None:
    page("long-context", 460, "Writing speed with and without cache compression", long_context)
    page("sweet-spot", 424, "Generation speed by number of expert layers on the GPU", sweet_spot)
    page("speed", 408, "Generation speed of microLLM and llama.cpp on two models", speeds)


if __name__ == "__main__":
    main()
