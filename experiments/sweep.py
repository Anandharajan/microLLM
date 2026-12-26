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
from microllm.planner import MIB, Config, Limits, estimate_memory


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
        "and the midpoint",
    )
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
        json.dumps(r["config"], sort_keys=True)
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
            if a.placements == "auto":
                numbers = around_the_limit(m, ctx, kv, free)
            else:
                numbers = sorted({min(int(n), m.n_layers) for n in a.placements.split(",")})
            for n in numbers:
                place = (m.n_layers + 1, n) if m.is_moe else (n, 0)
                settings.append(
                    (m, Config(m.name, str(path), ctx, *place, kv, 512, machine.threads))
                )
    random.Random(a.seed).shuffle(settings)  # so that slow drift does not look like an effect
    design = {
        "calibration_file": load_local(a.models[0]).name,
        "seed": a.seed,
        "placements": a.placements,
        "order": [[c.model, c.kv_type, c.gpu_layers, c.cpu_moe_layers] for _, c in settings],
    }
    (a.out / "design.json").write_text(json.dumps(design, indent=1), "utf-8")
    if a.dry_run:
        print(*design["order"], sep="\n")
        return

    for m, c in settings:
        if json.dumps(asdict(c), sort_keys=True) in done:
            continue
        row = {"config": asdict(c), "model": asdict(m), "depth": a.depth,
               "estimated_vram": estimate_memory(m, c).vram, "os": platform.platform(),
               "on_battery": hardware.on_battery(), "time": time.time(),
               "raw": [], "error": None, "spilled": False}  # fmt: skip
        gpu = hardware.detect(measure_ram=False).gpu
        row["vram_free_mib"] = gpu.free_mib if gpu else None
        watch = PeakVram()
        watch.start()
        try:
            row["raw"] = engine.bench(c, a.depth, a.prompt, a.gen, a.repeats)
            used = row["raw"][0]["gpu_buffers_mib"] if row["raw"] else None
            row["spilled"] = bool(gpu and used and used > gpu.free_mib)
        except engine.OutOfMemory:
            row["error"] = "out of memory"
        except engine.EngineError as e:
            row["error"] = str(e)
        row["vram_used_mib"] = watch.stop()
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        speed = [f"{r['avg_ts']:.2f}" for r in row["raw"] if r["n_gen"]]
        note = "spilled" * row["spilled"]
        place = (c.gpu_layers, c.cpu_moe_layers)
        print(m.name, c.kv_type, place, *(speed or [str(row["error"])[:80]]), note, flush=True)
        time.sleep(a.rest)


if __name__ == "__main__":
    main()
