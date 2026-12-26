"""Measure every weights x KV precision x placement setting, for judging the planner.

    python experiments/sweep.py results/laptop-olmoe model-Q8_0.gguf model-Q4_K_M.gguf ...

Each setting runs in its own llama-bench process and appends one line to sweep.jsonl, so an
interrupted sweep continues where it stopped. Settings that run out of memory are kept. Windows
drivers do not fail in that case but use slow shared memory; those rows are marked "spilled".
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import threading
import time
from dataclasses import asdict
from pathlib import Path

from microllm import engine, hardware
from microllm.gguf import ModelInfo, load_local
from microllm.planner import MIB, Config, Limits, candidates, estimate_memory


class PeakVram(threading.Thread):
    """Poll the GPU's used memory; the peak minus the start is what the run needed."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.start_mib = self.peak_mib = self.used()
        self.done = threading.Event()

    @staticmethod
    def used() -> int | None:
        smi = hardware.nvidia_smi()
        if not smi:
            return None
        r = subprocess.run(
            [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout.strip() else None

    def run(self) -> None:
        while self.peak_mib is not None and not self.done.wait(0.2):
            self.peak_mib = max(self.peak_mib, self.used() or 0)

    def stop(self) -> int | None:
        self.done.set()
        self.join()
        return None if self.peak_mib is None else self.peak_mib - self.start_mib


def around_the_limit(m: ModelInfo, ctx: int, kv: str, free_mib: int) -> list[int]:
    """Placements next to the point where the planner says the GPU is full, plus two far ones."""
    budget = (free_mib - Limits.margin_mib) * MIB
    last = m.n_layers if m.is_moe else 0

    def fits(n: int) -> bool:
        place = (m.n_layers + 1, n) if m.is_moe else (n, 0)
        return estimate_memory(m, Config(m.name, m.source, ctx, *place, kv)).vram <= budget

    order = range(m.n_layers + 1) if m.is_moe else range(m.n_layers + 1, -1, -1)
    limit = next((n for n in order if fits(n)), last)
    near = {n for n in (limit - 1, limit, limit + 1) if n in order}
    return sorted(near | {(limit + last) // 2, last})


def next_to_the_limit(m: ModelInfo, ctx: int, kv: str, free_mib: int, near: int) -> list[tuple]:
    """The fullest placement the planner allows and its neighbours, as (GPU layers, CPU experts).

    Unlike around_the_limit this also covers models that must leave whole layers in RAM.
    """
    budget = (free_mib - Limits.margin_mib) * MIB
    every = candidates(m, ctx, Limits(free_mib, 0, min_kv=kv), 0)
    line = [c for c in every if c.kv_type == kv and c.gpu_layers]
    first = next((i for i, c in enumerate(line) if estimate_memory(m, c).vram <= budget), None)
    if first is None:
        return []
    return [(c.gpu_layers, c.cpu_moe_layers) for c in line[max(0, first - near) : first + near + 1]]


def overflowed(buffers_mib: float | None, free_mib: int | None, peak_mib: int | None) -> bool:
    """Whether part of the model must have been in slow shared memory.

    Either llama.cpp allocated more than was free, or the GPU never held what it allocated.
    """
    if not buffers_mib:
        return False
    return bool((free_mib and buffers_mib > free_mib) or (peak_mib and peak_mib < buffers_mib))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("models", nargs="+")
    p.add_argument("--kv", default="f16,q8_0,q4_0")
    p.add_argument(
        "--placements",
        default="auto",
        help="CPU expert layers (GPU layers for dense models), such as 0,4,8;\n"
        "auto: the fullest placement the planner allows, one more and one less, the last one\n"
        "and the midpoint;\n"
        "limit: only the fullest allowed placement and --near neighbours on each side",
    )
    p.add_argument("--near", type=int, default=1)
    p.add_argument("--rounds", type=int, default=1, help="measure everything again, reshuffled")
    p.add_argument("--seed", type=int, default=0, help="run order; settings are shuffled")
    p.add_argument("--depth", type=int, default=3072, help="tokens already in the context")
    p.add_argument("--prompt", type=int, default=512)
    p.add_argument("--gen", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--rest", type=float, default=5, help="seconds between runs, to cool down")
    p.add_argument("--dry-run", action="store_true", help="only write and print the run order")
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / "sweep.jsonl"
    engine.find("llama-bench")  # stop here if llama.cpp is missing
    old = [json.loads(x) for x in log.open(encoding="utf-8")] if log.exists() else []
    # Running out of memory is a result; any other error is tried again.
    done = {
        (r.get("round", 0), json.dumps(r["config"], sort_keys=True))
        for r in old
        if r["raw"] or r["error"] == "out of memory"
    }
    machine = hardware.detect()
    (a.out / "machine.json").write_text(json.dumps(machine.as_dict(), indent=2), "utf-8")
    ctx = a.depth + a.prompt + a.gen

    free = machine.gpu.free_mib if machine.gpu else 0
    settings = []
    for path in a.models:
        m = load_local(path)
        for kv in a.kv.split(","):
            if a.placements == "limit":
                places = next_to_the_limit(m, ctx, kv, free, a.near)
            else:
                if a.placements == "auto":
                    numbers = around_the_limit(m, ctx, kv, free)
                else:
                    numbers = sorted({min(int(n), m.n_layers) for n in a.placements.split(",")})
                places = [(m.n_layers + 1, n) if m.is_moe else (n, 0) for n in numbers]
            for place in places:
                settings.append(
                    (m, Config(m.name, str(path), ctx, *place, kv, 512, machine.threads))
                )
    # Shuffled, so that slow drift does not look like an effect.
    order = random.Random(a.seed)
    settings = [(i, *s) for i in range(a.rounds) for s in order.sample(settings, len(settings))]
    design = {
        "calibration_file": load_local(a.models[0]).name,
        "seed": a.seed,
        "placements": a.placements,
        "order": [[c.model, c.kv_type, c.gpu_layers, c.cpu_moe_layers] for _, _, c in settings],
    }
    (a.out / "design.json").write_text(json.dumps(design, indent=1), "utf-8")
    if a.dry_run:
        print(*design["order"], sep="\n")
        return

    for i, m, c in settings:
        if (i, json.dumps(asdict(c), sort_keys=True)) in done:
            continue
        row = {"round": i, "config": asdict(c), "model": asdict(m), "depth": a.depth,
               "estimated_vram": estimate_memory(m, c).vram, "os": platform.platform(),
               "on_battery": hardware.on_battery(), "time": time.time(),
               "raw": [], "error": None, "spilled": False}  # fmt: skip
        gpu = hardware.detect(measure_ram=False).gpu
        row["vram_free_mib"] = gpu.free_mib if gpu else None
        watch = PeakVram()
        watch.start()
        try:
            row["raw"] = engine.bench(c, a.depth, a.prompt, a.gen, a.repeats)
        except engine.OutOfMemory:
            row["error"] = "out of memory"
        except engine.EngineError as e:
            row["error"] = str(e)
        row["vram_used_mib"] = watch.stop()
        used = row["raw"][0]["gpu_buffers_mib"] if row["raw"] else None
        row["spilled"] = overflowed(used, row["vram_free_mib"], row["vram_used_mib"])
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        speed = [f"{r['avg_ts']:.2f}" for r in row["raw"] if r["n_gen"]]
        note = "spilled" * row["spilled"]
        place = (c.gpu_layers, c.cpu_moe_layers)
        print(m.name, c.kv_type, place, *(speed or [str(row["error"])[:80]]), note, flush=True)
        time.sleep(a.rest)


if __name__ == "__main__":
    main()
