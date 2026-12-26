"""Print the result tables of one results folder as Markdown, straight from the raw logs.

    python experiments/report.py results/my-machine

Reads sweep.jsonl and, when present, quality.jsonl, evaluation.json and baselines.jsonl.
With --save-quality the measured losses are also added to the table that microLLM ships.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

QUALITY = Path(__file__).parents[1] / "src" / "microllm" / "data" / "quality.json"


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open(encoding="utf-8")] if path.exists() else []


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in line) + " |" for line in lines)


def sweep_table(rows: list[dict]) -> str:
    out = []
    for r in rows:
        c, gen = r["config"], [x for x in r["raw"] if x["n_gen"]]
        prompt = [x for x in r["raw"] if x["n_prompt"] and not x["n_gen"]]
        speed, spread = r["error"] or "no result", ""
        if gen:
            speed, s = f"{gen[0]['avg_ts']:.1f}", gen[0].get("samples_ts") or [gen[0]["avg_ts"]]
            spread = f"{min(s):.1f} to {max(s):.1f}"
        out.append([c["model"], c["kv_type"], c["cpu_moe_layers"], c["gpu_layers"],
                    speed + (", spilled" if r.get("spilled") else ""), spread,
                    f"{prompt[0]['avg_ts']:.0f}" if prompt else "", r.get("vram_used_mib") or "",
                    round(r["estimated_vram"] / 2**20)])  # fmt: skip
    out.sort(key=lambda x: (x[0], ["f16", "q8_0", "q4_0"].index(x[1]), x[2], -x[3]))
    return table(["File", "KV", "Experts in RAM", "GPU layers", "Tokens/s", "Range", "Prompt t/s",
                  "Peak MiB", "Estimated MiB"], out)  # fmt: skip


def choice_table(evaluation: dict) -> str:
    out = []
    for margin, limits in (
        (evaluation["margin_mib"], evaluation["limits"]),
        (100, evaluation["with_100_mib_margin"]),
    ):
        for limit in limits:
            loss = "none" if limit["max_loss"] is None else f"{limit['max_loss']:.4f}"
            for name in ("oracle", "planner", "weights 1st", "placement"):
                c = limit[name]
                row = ["nothing fits", "", "", ""]
                if c:
                    speed = f"{c['tps']:.1f}" if c["tps"] else c["error"]
                    row = [c["file"], c["kv"], c["cpu_moe"], speed]
                out.append([margin, loss, name, *row])
    return table(
        ["Margin MiB", "Loss limit", "Choice", "File", "KV", "Experts in RAM", "Tokens/s"], out
    )


def baseline_table(rows: list[dict]) -> str:
    out = []
    for r in rows:
        timings = [t for t in r.get("timings", []) if not t.get("warmup")]
        speeds = [
            t["predicted_per_second"]
            if "predicted_per_second" in t
            else t["eval_count"] / t["eval_duration"] * 1e9
            for t in timings
        ]
        speed = f"{mean(speeds):.1f}" if speeds else r["status"]
        spread = f"{min(speeds):.1f} to {max(speeds):.1f}" if speeds else ""
        out.append([r["label"], speed, spread, r.get("peak_vram_mib", "")])
    return table(["Setup", "Tokens/s", "Range", "Peak MiB"], out)


def save_quality(rows: list[dict], path: Path = QUALITY) -> None:
    data = json.loads(path.read_text("utf-8"))
    known = {(e["file"], e["kv"]): e for e in data["entries"]}
    known.update({(r["file"], r["kv"]): r for r in rows})
    data["entries"] = [known[k] for k in sorted(known)]
    path.write_text(json.dumps(data, indent=2) + "\n", "utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--save-quality", action="store_true")
    a = p.parse_args()
    if rows := read(a.folder / "sweep.jsonl"):
        print("## Every setting\n\n" + sweep_table(rows))
    if quality := read(a.folder / "quality.jsonl"):
        body = [[q["file"], q["kv"], f"{q['kld']:.5f}", f"{q['stderr']:.5f}"] for q in quality]
        print(f"\n## Quality loss against {quality[0]['reference']}\n\n"
              + table(["File", "KV", "Mean KL divergence", "Standard error"], body))  # fmt: skip
        if a.save_quality:
            save_quality(quality)
    if (path := a.folder / "evaluation.json").exists():
        e = json.loads(path.read_text("utf-8"))
        print("\n## Choices\n\n" + choice_table(e))
        errors = [[k, v["n"], f"{v['median']:.0%}", f"{v['worst']:.0%}"]
                  for k, v in e["blind_speed_error"].items() if v]  # fmt: skip
        print("\n## Blind speed error\n\n" + table(["File", "Settings", "Median", "Worst"], errors))
        print(f"\nMemory estimate minus measured peak, MiB: {e['memory_error_mib']}. "
              f"Wrongly judged to fit: {e['wrongly_judged_to_fit']}. "
              f"Wrongly judged not to fit: {e['wrongly_judged_not_to_fit']}.")  # fmt: skip
    if rows := read(a.folder / "baselines.jsonl"):
        print("\n## Other ways to run it\n\n" + baseline_table(rows))


if __name__ == "__main__":
    main()
