"""Compare the planner's choices with the best measured setting in a sweep.

    python experiments/evaluate.py results/laptop-olmoe

Speed constants are fitted on a few runs of the first weight file only, or of another sweep
with --calibrate-from. Runs that spilled are never used for fitting. Every other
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
from statistics import median

from microllm.gguf import ModelInfo
from microllm.hardware import gpu_bandwidth_gbps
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


def first_file(folder: Path) -> str | None:
    path = folder / "design.json"
    return json.loads(path.read_text("utf-8"))["calibration_file"] if path.exists() else None


def borderline(r: dict) -> bool:
    """Not marked as spilled, but within the driver's own memory use of the free memory."""
    used = (r["raw"][0].get("gpu_buffers_mib") if r["raw"] else None) or 0
    free = r.get("vram_free_mib") or 0
    return bool(free and not r.get("spilled") and used + DRIVER_MIB > free)


def calibration_rows(rows: list[dict], file: str, count: int) -> list[dict]:
    """Evenly spaced placements of one file with a 16-bit KV cache, among those that fitted."""
    line = [r for r in rows if r["m"].name == file and r["c"].kv_type == "f16"]
    line = sorted((r for r in line if r["tps"] and not r.get("spilled")),
                  key=lambda r: (r["c"].cpu_moe_layers, -r["c"].gpu_layers))  # fmt: skip
    step = max(1, (len(line) - 1) // max(1, count - 1))
    return line[::-step][:count]


def spread(errors: list[float]) -> dict | None:
    errors = sorted(errors)
    return errors and {"n": len(errors), "median": median(errors), "worst": errors[-1]} or None


def evaluate(
    rows: list[dict],
    loss: dict,
    vram_mib: int,
    prior: Speed,
    calib: int,
    first: str | None = None,  # the calibration file; default: the first one measured
    calibration: list[dict] | None = None,  # rows of another sweep on the same machine
    placement_file: str | None = None,  # fixed file of the placement-only choice
    margin_mib: int = Limits.margin_mib,  # the same safety margin users get
) -> dict:
    ran = [r for r in rows if r["tps"]]
    name = first or rows[0]["m"].name
    if calibration:
        used = calibration_rows(calibration, name, calib)
    else:
        used = calibration_rows(rows, name, calib)
    names = list(dict.fromkeys(r["m"].name for r in rows))
    base = name if name in names else placement_file or names[0]
    speed = calibrate([(r["m"], r["c"], r["tps"], r["depth"]) for r in used], prior)
    budget = (vram_mib - margin_mib) * MIB
    for r in used:
        r["pred"] = predict_speed(r["m"], r["c"], speed, r["depth"])
    for r in rows:
        r["pred"] = predict_speed(r["m"], r["c"], speed, r["depth"])
        r["too_big"] = bool(r.get("spilled")) or r["error"] == "out of memory"
        r["fits"] = estimate_memory(r["m"], r["c"]).vram <= budget
    # The speed model does not describe spilled runs, so they count as fit errors, not speed errors.
    blind = [r for r in ran if r not in used and not r["too_big"]]
    errors = {n: spread([abs(r["pred"] / r["tps"] - 1) for r in blind if r["m"].name == n])
              for n in names}  # fmt: skip
    memory = [estimate_memory(r["m"], r["c"]).vram / MIB - r["vram_used_mib"] for r in ran
              if r.get("vram_used_mib") and not r["too_big"]]  # fmt: skip

    def pick(allowed: list[dict]) -> dict | None:
        fits = [r for r in allowed if r["fits"]]
        return max(fits, key=lambda r: r["pred"], default=None)

    def show(r: dict | None) -> dict | None:
        if r is None:
            return None
        return {"file": r["m"].name, "kv": r["c"].kv_type, "cpu_moe": r["c"].cpu_moe_layers,
                "gpu_layers": r["c"].gpu_layers, "tps": r["tps"], "predicted": r["pred"],
                "error": r["error"], "spilled": bool(r.get("spilled"))}  # fmt: skip

    out = {
        "calibrated_on": [show(r) for r in used],
        "speed": vars(speed),
        "margin_mib": margin_mib,
        "blind_speed_error": errors,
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
            "placement": pick([r for r in f16 if r["m"].name == base]),
        }
        out["limits"].append({"max_loss": limit, **{k: show(v) for k, v in choices.items()}})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--calibration-runs", type=int, default=3)
    p.add_argument("--calibrate-from", type=Path, help="folder of another sweep on this machine")
    p.add_argument("--vram", type=int, help="MiB; default: free memory recorded before the sweep")
    a = p.parse_args()
    machine = json.loads((a.folder / "machine.json").read_text("utf-8"))
    vram = a.vram or machine["gpu"]["free_mib"]

    prior = Speed.from_bandwidth(gpu_bandwidth_gbps(machine["gpu"]["name"]), machine["ram_gbps"])
    other = load(a.calibrate_from)[0] if a.calibrate_from else None
    own = first_file(a.folder)
    first = (first_file(a.calibrate_from) or other[0]["m"].name) if other else own
    rows, loss = load(a.folder)
    result = evaluate(rows, loss, vram, prior, a.calibration_runs, first, other, own)
    # How much the choices depend on the safety margin. The first result is the reported one.
    result["with_100_mib_margin"] = evaluate(
        rows, loss, vram, prior, a.calibration_runs, first, other, own, margin_mib=100
    )["limits"]
    text = json.dumps(result, indent=2)
    (a.folder / "evaluation.json").write_text(text, "utf-8")
    print(text)


if __name__ == "__main__":
    main()
