import sys
from dataclasses import asdict
from pathlib import Path

import pytest
from test_planner import PRIOR, cfg, model

from microllm.planner import Limits, Speed, estimate_memory, predict_speed

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import evaluate  # noqa: E402

TRUTH = Speed(0.03, 0.09, 0.006)


def test_planner_matches_the_oracle_when_the_model_is_exact():
    rows, loss = [], {}
    for name, scale, w_loss in (("q4", 1.0, 0.02), ("q8", 2.0, 0.0)):
        m = model(name, scale=scale)
        m.params = 10**10
        for kv, kv_loss in (("f16", 0.0), ("q4_0", 0.01)):
            loss[name, kv] = w_loss + kv_loss
            for n in (0, 4, 8, 12, 16):
                c = cfg(m, ncmoe=n, kv=kv)
                fits = estimate_memory(m, c).vram <= 4000 * 2**20
                rows.append({
                    "m": m, "c": c, "config": asdict(c), "depth": 0,
                    "tps": predict_speed(m, c, TRUTH) if fits else None,
                    "error": None if fits else "out of memory", "raw": [],
                    "estimated_vram": 0, "vram_used_mib": None,
                })  # fmt: skip
    out = evaluate.evaluate(rows, loss, 4000 + Limits.margin_mib, PRIOR, 3)
    assert out["wrongly_judged_to_fit"] == out["wrongly_judged_not_to_fit"] == 0
    assert all(e["worst"] < 0.02 for e in out["blind_speed_error"].values())
    assert len(out["limits"]) == 4
    for limit in out["limits"]:
        assert limit["planner"]["tps"] == pytest.approx(limit["oracle"]["tps"])


def test_borderline_rows_are_listed():
    row = {"raw": [{"gpu_buffers_mib": 3900}], "vram_free_mib": 4000, "spilled": False}
    assert evaluate.borderline(row)
    assert not evaluate.borderline({**row, "vram_free_mib": 4100})
    assert not evaluate.borderline({**row, "spilled": True})


def test_calibration_skips_spilled_rows():
    m = model("q4")
    rows = [
        {"m": m, "c": cfg(m, ncmoe=n), "tps": 10.0, "spilled": n == 0} for n in (0, 4, 8, 12, 16)
    ]
    used = evaluate.calibration_rows(rows, "q4", 3)
    assert [r["c"].cpu_moe_layers for r in used] == [16, 12, 8]
