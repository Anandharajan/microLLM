import json
import sys
from pathlib import Path

import pytest
from helpers import tiny

from microllm import engine, hardware

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import sweep  # noqa: E402


def test_sweep_resumes_and_marks_spilled_rows(tmp_path, monkeypatch):
    tiny(tmp_path / "m.gguf", experts=8, used=2)
    gpu = hardware.GPU(0, "Quadro P1000", 4096, 4000)
    machine = hardware.Machine("Test", "cpu", 6, 32000, 16000, 20.0, gpu)
    calls = []

    def bench(c, *args):
        calls.append(c)
        if c.kv_type == "f16":
            raise engine.OutOfMemory("no room")
        buffers = 4500 if c.cpu_moe_layers == 0 else 3000
        return [{"n_prompt": 0, "n_gen": 64, "avg_ts": 5.0, "gpu_buffers_mib": buffers}]

    monkeypatch.setattr(hardware, "detect", lambda *a, **k: machine)
    monkeypatch.setattr(hardware, "nvidia_smi", lambda: None)
    monkeypatch.setattr(engine, "bench", bench)
    monkeypatch.setattr(engine, "find", lambda tool: tool)
    out = tmp_path / "out"
    args = [str(out), str(tmp_path / "m.gguf"), "--kv", "f16,q8_0", "--rest", "0"]
    for placements in ("0,2", "0,2,4"):
        monkeypatch.setattr(sys, "argv", ["sweep", *args, "--placements", placements])
        sweep.main()
    rows = [json.loads(x) for x in (out / "sweep.jsonl").read_text("utf-8").splitlines()]
    assert len(calls) == len(rows) == 6
    assert sum(r["error"] == "out of memory" for r in rows) == 3
    assert [r["config"]["cpu_moe_layers"] for r in rows if r["spilled"]] == [0]
    assert pytest.approx(5.0) == rows[2]["raw"][0]["avg_ts"]
