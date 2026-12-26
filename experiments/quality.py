"""Measure the quality loss of each weights x KV precision pair as mean KL divergence.

    python experiments/quality.py results/laptop-olmoe text.txt REFERENCE.gguf MODEL.gguf ...

The reference model runs once with a 16-bit KV cache and its token probabilities are saved.
Every pair is then compared with them by llama-perplexity. All loss numbers are therefore
relative to the reference file, which is recorded in the output.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from microllm import engine
from microllm.gguf import load_local

MEAN = re.compile(r"Mean\s+KLD:\s*(-?[\d.]+)\s*±\s*([\d.]+)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("text")
    p.add_argument("reference")
    p.add_argument("models", nargs="+")
    p.add_argument("--kv", default="f16,q8_0,q4_0")
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--chunks", type=int, default=16)
    p.add_argument("--extra", default="", help="more llama-perplexity options, such as '-ngl 0'")
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    base, log = a.out / "reference.kld", a.out / "quality.jsonl"
    exe = engine.find("llama-perplexity")

    def run(model: str, kv: str, *more: str) -> str:
        cmd = [exe, "-m", model, "-c", str(a.context), "-ctk", kv, "-ctv", kv, "-fa", "on",
               "--chunks", str(a.chunks), "--kl-divergence-base", str(base), *more,
               *a.extra.split()]  # fmt: skip
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            raise SystemExit(f"{' '.join(cmd)}\n{r.stderr[-1500:]}")
        return r.stdout + r.stderr

    reference = load_local(a.reference).name
    common = {"reference": reference, "context": a.context, "chunks": a.chunks}

    def save(name: str, kv: str, kld: float, stderr: float) -> None:
        row = {"file": name, "kv": kv, "kld": kld, "stderr": stderr, **common}
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(name, kv, kld, flush=True)

    if not base.exists():
        run(a.reference, "f16", "-f", a.text)
        save(reference, "f16", 0.0, 0.0)  # by definition, so it can be chosen in the evaluation
    done = set()
    if log.exists():
        done = {(r["file"], r["kv"]) for r in map(json.loads, log.open(encoding="utf-8"))}
    for model in a.models:
        name = load_local(model).name
        for kv in a.kv.split(","):
            if (name, kv) in done:
                continue
            # llama-perplexity sometimes exits before its last lines are written, so try again.
            for _ in range(3):
                text = run(model, kv, "--kl-divergence")
                (a.out / f"{name}-{kv}.log").write_text(text, "utf-8")
                found = MEAN.search(text)
                if found:
                    break
            else:
                raise SystemExit("llama-perplexity printed no mean KL divergence")
            save(name, kv, float(found[1]), float(found[2]))


if __name__ == "__main__":
    main()
