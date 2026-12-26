"""Compare the planner's choices with the best measured setting in a sweep.

    python experiments/evaluate.py results/laptop-olmoe

Speed constants are fitted on a few calibration runs of one weight file only. Every other
setting is then predicted blind. For each quality limit the script compares four choices:

  oracle      the fastest setting that ran, found by looking at all measurements
  planner     weights, KV precision and placement chosen together by predicted speed
  weights 1st the best-quality weights with a 16-bit KV cache, then the best placement
  placement   the calibration file and a 16-bit KV cache; only the placement is chosen
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from microllm.gguf import ModelInfo
from microllm.planner import (
    DRIVER_MIB,
    MIB,
    Config,
    Limits,
    Speed,
    calibrate,
    estimate_memory,
    predict_speed,
)


def load(folder: Path) -> tuple[list[dict], dict]:
    rows = []
    for line in (folder / "sweep.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if not r["raw"] and r["error"] != "out of memory":
            continue  # a failure that says nothing about the setting; sweep.py retries it
        r["m"], r["c"] = ModelInfo(**r["model"]), Config(**r["config"])
        gen = [x["avg_ts"] for x in r["raw"] if x["n_gen"]]
        r["tps"] = gen[0] if gen else None
        rows.append(r)
    loss = {}
    path = folder / "quality.jsonl"
    if path.exists():
        for q in map(json.loads, path.open(encoding="utf-8")):
            loss[q["file"], q["kv"]] = q["kld"]
    return rows, loss


def borderline(r: dict) -> bool:
    """Not marked as spilled, but within the driver's own memory use of the free memory."""
    used = (r["raw"][0].get("gpu_buffers_mib") if r["raw"] else None) or 0
    free = r.get("vram_free_mib") or 0
    return bool(free and not r.get("spilled") and used + DRIVER_MIB > free)


def evaluate(rows: list[dict], loss: dict, vram_mib: int, prior: Speed, calib: int) -> dict:
    ran = [r for r in rows if r["tps"]]
    by_file: dict[str, list[dict]] = {}
    for r in ran:
        if r["c"].kv_type == "f16":
            by_file.setdefault(r["m"].name, []).append(r)
    name = max(by_file, key=lambda k: len(by_file[k]))
    line = sorted(by_file[name], key=lambda r: r["c"].cpu_moe_layers)
    step = max(1, (len(line) - 1) // max(1, calib - 1))
    used = line[::-step][:calib]
    speed = calibrate([(r["m"], r["c"], r["tps"], r["depth"]) for r in used], prior)
    budget = (vram_mib - Limits.margin_mib) * MIB  # the same safety margin users get
    for r in rows:
        r["pred"] = predict_speed(r["m"], r["c"], speed, r["depth"])
        r["too_big"] = bool(r.get("spilled")) or r["error"] == "out of memory"
        r["fits"] = estimate_memory(r["m"], r["c"]).vram <= budget
    blind = [r for r in ran if r not in used]
    errors = sorted(abs(r["pred"] / r["tps"] - 1) for r in blind)
    memory = [estimate_memory(r["m"], r["c"]).vram / MIB - r["vram_used_mib"] for r in ran
              if r.get("vram_used_mib") and not r.get("spilled")]  # fmt: skip

    def pick(allowed: list[dict]) -> dict | None:
        fits = [r for r in allowed if r["fits"]]
        return max(fits, key=lambda r: r["pred"], default=None)

    def show(r: dict | None) -> dict | None:
        if r is None:
            return None
        return {"file": r["m"].name, "kv": r["c"].kv_type, "cpu_moe": r["c"].cpu_moe_layers,
                "gpu_layers": r["c"].gpu_layers, "tps": r["tps"], "error": r["error"],
                "spilled": bool(r.get("spilled"))}  # fmt: skip

    out = {
        "calibrated_on": [show(r) for r in used],
        "speed": vars(speed),
        "blind_settings": len(blind),
        "median_speed_error": errors[len(errors) // 2] if errors else None,
        "worst_speed_error": errors[-1] if errors else None,
        "memory_error_mib": {"min": min(memory), "max": max(memory)} if memory else None,
        "wrongly_judged_to_fit": sum(r["fits"] and r["too_big"] for r in rows),
        "wrongly_judged_not_to_fit": sum(not r["fits"] and not r["too_big"] for r in rows),
        "borderline_spill": [show(r) for r in rows if borderline(r)],
        "limits": [],
    }
    for limit in sorted(set(loss.values())) or [None]:
        key = lambda r: (r["m"].name, r["c"].kv_type)  # noqa: E731
        ok = [r for r in rows if limit is None or loss.get(key(r), 9e9) <= limit]
        f16 = [r for r in ok if r["c"].kv_type == "f16"]
        best = max((r["m"].quality_rank for r in f16), default=None)
        choices = {
            "oracle": max((r for r in ok if r["tps"]), key=lambda r: r["tps"], default=None),
            "planner": pick(ok),
            "weights 1st": pick([r for r in f16 if r["m"].quality_rank == best]),
            "placement": pick([r for r in f16 if r["m"].name == name]),
        }
        out["limits"].append({"max_loss": limit, **{k: show(v) for k, v in choices.items()}})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--calibration-runs", type=int, default=3)
    p.add_argument("--vram", type=int, help="MiB; default: free memory recorded before the sweep")
    a = p.parse_args()
    machine = json.loads((a.folder / "machine.json").read_text("utf-8"))
    vram = a.vram or machine["gpu"]["free_mib"]
    from microllm.hardware import gpu_bandwidth_gbps

    prior = Speed.from_bandwidth(gpu_bandwidth_gbps(machine["gpu"]["name"]), machine["ram_gbps"])
    result = evaluate(*load(a.folder), vram, prior, a.calibration_runs)
    text = json.dumps(result, indent=2)
    (a.folder / "evaluation.json").write_text(text, "utf-8")
    print(text)


if __name__ == "__main__":
    main()
