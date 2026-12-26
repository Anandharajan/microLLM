"""Time llama-server on real text with a nearly full context.

    python experiments/serve.py OUT.jsonl LABEL MODEL.gguf TEXT CTX -- <llama-server options>

One request fills the context up to 576 tokens before its end. A second one sends the same text
plus 512 new tokens and generates 64, and its timings are kept. The same prompt lengths are used
by sweep.py.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from sweep import PeakVram, overflowed

from microllm import engine, hardware

PORT = 18182
TAIL, GEN = 512, 64


def call(path: str, body: dict) -> dict:
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def wait_ready(p: subprocess.Popen, seconds: int = 600) -> None:
    end = time.time() + seconds
    while time.time() < end:
        if p.poll() is not None:
            raise engine.EngineError(f"llama-server stopped with code {p.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2):
                return
        except OSError:
            time.sleep(0.5)
    raise engine.EngineError("llama-server did not become ready")


def measure(model: str, text: str, ctx: int, options: list[str], repeats: int) -> dict:
    gpu = hardware.detect(measure_ram=False).gpu
    free = gpu.free_mib if gpu else None
    cmd = [engine.find("llama-server"), "-m", model, "-c", str(ctx), "-np", "1",
           "--host", "127.0.0.1", "--port", str(PORT), *options]  # fmt: skip
    row = {"cmd": cmd, "vram_free_mib": free, "timings": [], "error": None}
    watch = PeakVram()
    watch.start()
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(p)
            words = Path(text).read_text("utf-8")
            tokens = call("/tokenize", {"content": words})["tokens"]
            size = ctx - GEN
            if len(tokens) < size:
                raise engine.EngineError("the text is too short for this context")
            step = min(size, max(0, len(tokens) - size) // max(1, repeats - 1))
            for i in range(repeats):
                part = tokens[i * step : i * step + size]
                opt = {"temperature": 0, "ignore_eos": True, "cache_prompt": True}
                call("/completion", {"prompt": part[:-TAIL], "n_predict": 0, **opt})
                r = call("/completion", {"prompt": part, "n_predict": GEN, **opt})
                row["timings"].append(r["timings"])
        except (engine.EngineError, OSError) as e:
            row["error"] = str(e)
        finally:
            if p.poll() is None:
                p.terminate()  # only the server started above
            p.wait(60)
        log.seek(0)
        out = log.read().decode("utf-8", "replace")
    row["vram_used_mib"] = watch.stop()
    row["gpu_buffers_mib"] = engine.gpu_buffers_mib(out)
    row["spilled"] = overflowed(row["gpu_buffers_mib"], free, row["vram_used_mib"])
    if row["error"]:
        row["log_end"] = out[-1500:]
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("label")
    p.add_argument("model")
    p.add_argument("text")
    p.add_argument("ctx", type=int)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("options", nargs="*")
    a = p.parse_args()
    row = {"label": a.label, "model": Path(a.model).stem, "ctx": a.ctx, "time": time.time(),
           "on_battery": hardware.on_battery(),
           **measure(a.model, a.text, a.ctx, a.options, a.repeats)}  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    speeds = [round(t["predicted_per_second"], 2) for t in row["timings"]]
    print(a.label, a.ctx, speeds, row["error"] or "", flush=True)


if __name__ == "__main__":
    main()
