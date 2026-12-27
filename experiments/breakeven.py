"""When does compressing the KV cache pay? The analysis described in docs/breakeven.md.

python experiments/breakeven.py results/p1000-kv-final
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

from microllm.gguf import ModelInfo
from microllm.planner import (
    KV_BYTES,
    KV_ORDER,
    MIB,
    Config,
    Limits,
    Speed,
    _on_gpu,
    _solve,
    estimate_memory,
)

# The constants behind the forecast in docs/kv-test.md, fitted on each model of test 1. The ranges
# in its table are the spread between these two.
TEST1 = {
    "M0 OLMoE": Speed(0.0199, 0.0644, 0.0040, calibrated=True),
    "M0 Granite": Speed(0.0343, 0.1187, 0.0046, calibrated=True),
}
FIXED_S = 0.004
MAX_LOSS = 0.01
MIN_GAIN = 0.05
PROMPT = 512  # new tokens read per turn, as timed by sweep.py


def load(path: Path) -> list[dict]:
    """One entry per setting that ran without overflowing, with all its timed repeats."""
    found: dict[str, dict] = {}
    bad = set()
    for line in path.read_text("utf-8").splitlines():
        r = json.loads(line)
        key = json.dumps(r["config"], sort_keys=True)
        gen = [x for x in r["raw"] if x["n_gen"]]
        if not r["raw"] and r["error"] != "out of memory":
            continue
        if r["spilled"] or not gen:
            bad.add(key)
            continue
        s = found.setdefault(
            key,
            {
                "model": ModelInfo(**r["model"]),
                "config": Config(**r["config"]),
                "depth": r["depth"],
                "free": r["vram_free_mib"],
                "speeds": [],
                "prompt": [],
            },
        )
        s["speeds"] += gen[0]["samples_ts"]
        s["prompt"] += [v for x in r["raw"] if not x["n_gen"] for v in x["samples_ts"]]
    return [s for k, s in found.items() if k not in bad]


def terms(s: dict, split: bool) -> list[float]:
    """GB read per token: GPU, CPU weights and, if split, the cache in RAM by format."""
    m, c = s["model"], s["config"]
    on = _on_gpu(m, c)
    cache = m.kv_values_per_token * s["depth"] * KV_BYTES["f16"] / m.n_layers / 1e9
    gpu = sum(m.layer_dense[i] / 1e9 + cache for i in range(m.n_layers) if on[i])
    cpu = sum(m.layer_dense[i] / 1e9 for i in range(m.n_layers) if not on[i])
    gpu, cpu = (gpu + m.output / 1e9, cpu) if c.gpu_layers else (gpu, cpu + m.output / 1e9)
    in_ram = cache * on.count(False)
    if not split:
        return [gpu, cpu + in_ram]
    return [gpu, cpu, *(in_ram if c.kv_type == k else 0.0 for k in KV_ORDER)]


def fit(data: list[dict], split: bool) -> list[float]:
    """Least squares on relative error, with the fixed cost held and no negative constants."""
    rows = []
    for s in data:
        v = median(s["speeds"])
        rows.append(([x * v for x in terms(s, split)], 1 - FIXED_S * v))
    n = len(rows[0][0])
    free = {i for i in range(n) if any(x[i] for x, _ in rows)}
    while True:
        idx = sorted(free)
        a = [[sum(x[i] * x[j] for x, _ in rows) for j in idx] for i in idx]
        b = [sum(x[i] * y for x, y in rows) for i in idx]
        w = dict(zip(idx, _solve(a, b), strict=True))
        negative = [i for i in idx if w[i] < 0]
        if not negative:
            return [w.get(i, 0.0) for i in range(n)]
        free -= set(negative)


def speed(s: dict, w: list[float], split: bool, fixed: float = FIXED_S) -> float:
    return 1 / (sum(x * k for x, k in zip(terms(s, split), w, strict=True)) + fixed)


def break_even(m: ModelInfo, c: Config, free_mib: float, kv: str) -> int:
    """The longest context at which every layer and the whole cache fit on the GPU, or 0."""
    budget = (free_mib - Limits.margin_mib) * MIB
    lo, hi = 0, m.context_max or 1 << 20

    def fits(ctx: int) -> bool:
        full = replace(c, ctx=ctx, gpu_layers=m.n_layers + 1, cpu_moe_layers=0, kv_type=kv)
        return estimate_memory(m, full).vram <= budget

    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if fits(mid) else (lo, mid - 1)
    return lo


def turn(base: dict, best: dict) -> dict:
    """Answer lengths at which the compressed setting finishes a turn of PROMPT new tokens first.

    It wins between "from" and "to" tokens. No "to" means that it keeps winning, no "from" never.
    """
    read_f16, read_best = PROMPT / median(base["prompt"]), PROMPT / median(best["prompt"])
    extra = read_best - read_f16
    saved = 1 / median(base["speeds"]) - 1 / median(best["speeds"])
    start = 0.0 if extra <= 0 else extra / saved if saved > 0 else None
    end = extra / saved if extra <= 0 and saved < 0 else None
    return {
        "read_s": {"f16": read_f16, "best": read_best},
        "wins_from_tokens": start,
        "wins_to_tokens": end,
    }


def analyse(folder: Path) -> dict:
    sweeps = {}
    for path in sorted(folder.glob("*/ctx-*/sweep.jsonl")):
        ctx = int(path.parent.name.split("-")[1])
        sweeps[path.parent.parent.name, ctx] = load(path)
    small = [s for (name, _), d in sweeps.items() if "4B" in name for s in d]
    large = [s for (name, _), d in sweeps.items() if "8B" in name for s in d]
    models = {
        **{k: ([v.gpu_s_per_gb, v.cpu_s_per_gb], False, v.fixed_s) for k, v in TEST1.items()},
        "M1": (fit(small, False), False, FIXED_S),
        "M2": (fit(small, True), True, FIXED_S),
    }
    out: dict = {"constants_s_per_gb": {k: v[0] for k, v in models.items()}, "points": []}
    out["median_error"] = {
        k: {
            who: median(abs(speed(s, *v) / median(s["speeds"]) - 1) for s in d)
            for who, d in (("4B (fitted)", small), ("8B (held out)", large))
        }
        for k, v in models.items()
    }
    for (name, ctx), data in sweeps.items():
        scored = sorted(
            int(p.name.split("-")[1])
            for p in (folder / name).glob("kld-*")
            if (p / "quality.jsonl").exists()
        )
        use = max((c for c in scored if c <= ctx), default=scored[0])
        text = (folder / name / f"kld-{use}/quality.jsonl").read_text("utf-8")
        loss = {q["kv"]: q["kld"] for q in map(json.loads, text.splitlines())}
        allowed = [s for s in data if s["config"].kv_type == "f16"
                   or loss.get(s["config"].kv_type, 1) <= MAX_LOSS]  # fmt: skip
        f16 = [s for s in data if s["config"].kv_type == "f16"]
        packed = [s for s in allowed if s["config"].kv_type != "f16"]
        first = data[0]
        limit = break_even(first["model"], first["config"], median(s["free"] for s in data), "f16")
        point = {"model": name, "ctx": ctx, "c_star": limit, "beyond": ctx > limit}
        if f16 and packed:
            base = max(f16, key=lambda s: median(s["speeds"]))
            best = max(packed, key=lambda s: median(s["speeds"]))
            gain = median(best["speeds"]) / median(base["speeds"]) - 1
            clear = min(best["speeds"]) > max(base["speeds"])
            point |= {
                "gain": gain,
                "pays": gain >= MIN_GAIN and clear,
                "turn": turn(base, best),
                "layers": {"f16": base["config"].gpu_layers, "best": best["config"].gpu_layers},
                "predicted": {
                    k: max(speed(s, *v) for s in packed) / max(speed(s, *v) for s in f16) - 1
                    for k, v in models.items()
                },
            }
            point["rule_agrees"] = point["pays"] == point["beyond"]
        out["points"].append(point)
    error = {k: v["8B (held out)"] for k, v in out["median_error"].items()}
    w = models["M2"][0]
    # A format that was never in RAM in the fitted data has no constant of its own, only a zero.
    seen = {k: any(terms(s, True)[2 + i] for s in small) for i, k in enumerate(KV_ORDER)}
    out["measured_in_ram"] = {"4B": seen, "8B": {
        k: any(terms(s, True)[2 + i] for s in large) for i, k in enumerate(KV_ORDER)}}  # fmt: skip
    out["explanation_supported"] = (
        seen["f16"] and seen["q8_0"] and error["M2"] < error["M1"] and w[2] >= 2 * w[3] > 0
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("folder", type=Path, help="merged test 2 results")
    a = p.parse_args()
    print(json.dumps(analyse(a.folder), indent=2))


if __name__ == "__main__":
    main()
