"""The second test: when is it worth choosing KV precision together with the placement?

    python experiments/kv_test.py run results/p1000-kv MODELS_FOLDER TEXT
    python experiments/kv_test.py report results/p1000-kv

The questions, rules and predictions were written down before the runs, in docs/kv-test.md.
"run" continues where it stopped, waits for mains power, and stops at the first failing stage.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import evaluate

from microllm import hardware
from microllm.gguf import load_local
from microllm.planner import (
    KV_ORDER,
    Config,
    Limits,
    Speed,
    calibrate,
    estimate_memory,
    predict_speed,
    search,
)

HERE = Path(__file__).parent
# file, contexts to time, contexts to measure the quality loss at
CASES = [
    ("Qwen_Qwen3-4B-Q4_K_M", [4096, 16384, 32768], [4096, 16384]),
    ("Qwen_Qwen3-8B-Q4_K_M", [8192, 16384], [8192, 16384]),
]
PROMPT, GEN = 512, 64
MAX_LOSS = 0.01  # nats per token against the same file with an f16 cache
MIN_GAIN = 0.05
SCORED = 16384  # tokens of text per quality measurement


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()]


def losses(out: Path, name: str, contexts: list[int], ctx: int) -> dict[tuple[str, str], float]:
    """Measured loss at this context, or at the longest shorter one that was measured."""
    use = max((c for c in contexts if c <= ctx), default=contexts[0])
    return {(q["file"], q["kv"]): q["kld"] for q in read(out / name / f"kld-{use}/quality.jsonl")}


def machine_speed(out: Path) -> tuple[dict, Speed]:
    machine = json.loads((out / "machine.json").read_text("utf-8"))
    gpu = hardware.gpu_bandwidth_gbps(machine["gpu"]["name"])
    return machine, Speed.from_bandwidth(gpu, machine["ram_gbps"])


def picks(out: Path, path: Path, ctx: int, loss: dict) -> dict[str, Config]:
    """What the planner chooses without any speed measurement: jointly, and with f16 only."""
    machine, prior = machine_speed(out)
    m = load_local(str(path))
    found = {}
    for label, table in (
        ("joint", loss),
        ("f16 only", {k: v for k, v in loss.items() if k[1] == "f16"}),
    ):
        limits = Limits(machine["gpu"]["free_mib"], machine["ram_free_mib"], min_kv="q4_0",
                        max_loss=MAX_LOSS)  # fmt: skip
        plans = search([m], ctx, limits, prior, table, machine["threads"])
        if plans:
            found[label] = plans[0].config
    return found


def run(out: Path, models: Path, text: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "machine.json").exists():
        machine = hardware.detect().as_dict()
        (out / "machine.json").write_text(json.dumps(machine, indent=2), "utf-8")

    def stage(name: str, *cmd: object) -> None:
        if any(s["stage"] == name and s["exit"] == 0 for s in read(out / "stages.jsonl")):
            return
        while hardware.on_battery():
            time.sleep(10)
        start = time.time()
        print("==", name, flush=True)
        code = subprocess.run([sys.executable, *map(str, cmd)]).returncode
        row = {"stage": name, "start": start, "seconds": time.time() - start, "exit": code}
        with (out / "stages.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if code:
            raise SystemExit(f"{name} failed with exit code {code}")

    for name, contexts, scored in CASES:
        path = models / f"{name}.gguf"
        if not path.exists():
            raise SystemExit(f"{path} is missing")
        for ctx in contexts:
            stage(f"{name} sweep {ctx}", HERE / "sweep.py", out / name / f"ctx-{ctx}", path,
                  "--placements", "limit", "--rounds", 2, "--repeats", 3,
                  "--depth", ctx - PROMPT - GEN)  # fmt: skip
        for ctx in scored:
            folder = out / name / f"kld-{ctx}"
            stage(f"{name} quality {ctx}", HERE / "quality.py", folder, text, path, path,
                  "--context", ctx, "--chunks", SCORED // ctx)  # fmt: skip
            (folder / "reference.kld").unlink(missing_ok=True)  # several GB each
        for ctx in contexts[-1:]:  # the server comparison is decided at the longest context
            chosen = picks(out, path, ctx, losses(out, name, scored, ctx))
            servers = {k: ["--fit", "off", *c.args()] for k, c in chosen.items()}
            for kv in KV_ORDER[:2]:
                servers[f"auto-fit {kv}"] = ["-fitt", "128", "-ctk", kv, "-ctv", kv, "-fa", "on",
                                             "-fitc", str(ctx)]  # fmt: skip
            for label, options in servers.items():
                stage(f"{name} server {ctx} {label}", HERE / "serve.py", out / "servers.jsonl",
                      label, path, text, ctx, "--", *options)  # fmt: skip


def samples(rows: list[dict]) -> dict[Config, list[float]]:
    """Every timed repeat of each setting, over all rounds; none for settings that overflowed."""
    found: dict[Config, list[float]] = {}
    bad = set()
    for r in rows:
        c = Config(**r["config"])
        if not r["raw"] and r["error"] != "out of memory":
            continue  # a failure that says nothing about the setting; sweep.py tried it again
        gen = [x for x in r["raw"] if x["n_gen"]]
        if r["spilled"] or not gen:
            bad.add(c)
        else:
            found.setdefault(c, []).extend(gen[0]["samples_ts"])
    return {c: v for c, v in found.items() if c not in bad}


def fastest(runs: dict[Config, list[float]], kinds: list[str]) -> Config | None:
    return max((c for c in runs if c.kv_type in kinds), key=lambda c: median(runs[c]), default=None)


def verdict(joint: list[float], f16: list[float]) -> str:
    gain = median(joint) / median(f16) - 1
    if gain >= MIN_GAIN and min(joint) > max(f16):
        return "helps"
    return "hurts" if gain <= -MIN_GAIN and max(joint) < min(f16) else "no clear difference"


def summary(out: Path) -> list[dict]:
    _, prior = machine_speed(out)
    result = []
    for name, contexts, scored in CASES:
        # Constants are fitted on the f16 runs at the shortest context and predict the rest.
        first, _ = evaluate.load(out / name / f"ctx-{contexts[0]}")
        known = evaluate.calibration_rows(first, first[0]["m"].name, 3)
        speed = calibrate([(r["m"], r["c"], r["tps"], r["depth"]) for r in known], prior)
        for ctx in contexts:
            rows = read(out / name / f"ctx-{ctx}/sweep.jsonl")
            m = evaluate.load(out / name / f"ctx-{ctx}")[0][0]["m"]
            runs = samples(rows)
            loss = losses(out, name, scored, ctx)
            allowed = [k for k in KV_ORDER if loss.get((m.name, k), 9e9) <= MAX_LOSS]
            best = {k: fastest(runs, [k]) for k in KV_ORDER}
            joint, f16 = fastest(runs, allowed), best["f16"]
            errors = [abs(predict_speed(m, c, speed, ctx - PROMPT - GEN) / median(v) - 1)
                      for c, v in runs.items()]  # fmt: skip
            result.append({
                "model": m.name, "ctx": ctx,
                "loss": {k: loss.get((m.name, k)) for k in KV_ORDER},
                "allowed": allowed,
                "best": {k: c and {"place": [c.gpu_layers, c.cpu_moe_layers],
                                   "tps": median(runs[c]),
                                   "range": [min(runs[c]), max(runs[c])], "n": len(runs[c])}
                         for k, c in best.items()},
                "verdict": ("only a compressed cache was measured to fit" if joint and not f16
                            else verdict(runs[joint], runs[f16]) if joint else "nothing fits"),
                "gain": median(runs[joint]) / median(runs[f16]) - 1 if joint and f16 else None,
                "speed_error": {"median": median(errors), "worst": max(errors)} if errors else None,
                "allowed_but_overflowed": len({
                    c for r in rows if r["spilled"] or r["error"] == "out of memory"
                    for c in [Config(**r["config"])] if fits(m, c, r["vram_free_mib"])}),
                "server": {s["label"]: {"tps": [t["predicted_per_second"] for t in s["timings"]],
                                        "spilled": s["spilled"], "error": s["error"]}
                           for s in read(out / "servers.jsonl")
                           if s["model"] == name and s["ctx"] == ctx},
            })  # fmt: skip
    return result


def fits(m, c: Config, free_mib: int) -> bool:
    return estimate_memory(m, c).vram <= (free_mib - Limits.margin_mib) * (1 << 20)


def report(out: Path) -> None:
    rows = summary(out)
    (out / "summary.json").write_text(json.dumps(rows, indent=1), "utf-8")

    def cell(b: dict | None) -> str:
        if not b:
            return "does not fit"
        return f"{b['tps']:.1f} ({b['range'][0]:.1f} to {b['range'][1]:.1f})"

    print("| Model | Context | f16 | q8_0 | q4_0 | Loss q8_0 / q4_0 | Joint choice |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        gain = "" if r["gain"] is None else f" ({r['gain']:+.0%})"
        loss = " / ".join("?" if r["loss"][k] is None else f"{r['loss'][k]:.4f}"
                          for k in KV_ORDER[1:])  # fmt: skip
        print("|", " | ".join([r["model"], str(r["ctx"]), *(cell(r["best"][k]) for k in KV_ORDER),
                               loss, r["verdict"] + gain]), "|")  # fmt: skip
    print("\n| Model | Context | Server setting | Tokens per second |\n| --- | --- | --- | --- |")
    for r in rows:
        for label, s in r["server"].items():
            tps = s["tps"]
            text = s["error"] or f"{median(tps):.1f} ({min(tps):.1f} to {max(tps):.1f})"
            print(f"| {r['model']} | {r['ctx']} | {label} | {text}{' (spilled)' * s['spilled']} |")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("models", type=Path)
    r.add_argument("text")
    sub.add_parser("report").add_argument("out", type=Path)
    a = p.parse_args()
    run(a.out, a.models, a.text) if a.what == "run" else report(a.out)


if __name__ == "__main__":
    main()
