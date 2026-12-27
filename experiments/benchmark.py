"""Task scores and time on OLMoE: 100 GSM8K, 200 MMLU and 50 lookup questions in six setups.

    python experiments/benchmark.py prepare results/p1000-benchmark GSM8K_test.jsonl MMLU_data.tar
    python experiments/benchmark.py run results/p1000-benchmark MODELS_FOLDER
    python experiments/benchmark.py report results/p1000-benchmark

GSM8K_test.jsonl is grade_school_math/data/test.jsonl of github.com/openai/grade-school-math, and
MMLU_data.tar is the archive linked from github.com/hendrycks/test. The questions, prompts, scoring
and setups below were fixed before any answer was generated. "prepare" writes the questions to
questions.json, which should be committed before "run". "run" continues where it stopped.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import subprocess
import tarfile
import tempfile
import time
from math import comb, sqrt
from pathlib import Path

from kv_test import read
from serve import PORT, call, wait_ready
from sweep import PeakVram, overflowed

from microllm import engine, gguf, hardware, planner

CTX = 4096
SEED = 1
FILE = "OLMoE-1B-7B-0125-Instruct-{}.gguf"
SETUPS = [  # id, description, weight file, KV format; None leaves everything to llama.cpp
    ("default", "llama.cpp defaults", "Q4_K_M", None),
    ("planner", "microLLM's choice", "Q4_K_M", "f16"),
    ("q8_0-kv", "microLLM, q8_0 cache", "Q4_K_M", "q8_0"),
    ("q4_0-kv", "microLLM, q4_0 cache", "Q4_K_M", "q4_0"),
    ("large", "microLLM, larger file", "Q8_0", "f16"),
    ("small", "microLLM, smaller file", "Q3_K_M", "f16"),
]
GSM_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
RECORDS, LISTS = 210, 5  # about 3,500 tokens per list


def gsm8k(path: Path) -> list[dict]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != GSM_SHA:
        raise SystemExit(f"{path} is not the expected GSM8K test file")
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines()]
    return [
        {"id": f"gsm8k-{i}", "task": "gsm8k", "max_tokens": 512,
         "expect": rows[i]["answer"].split("####")[1].strip().replace(",", ""),
         "prompt": rows[i]["question"] + "\n\nSolve the problem step by step. End with a line that "
                   'says "Answer:" followed by the number only.'}
        for i in random.Random(SEED).sample(range(len(rows)), 100)
    ]  # fmt: skip


def mmlu(path: Path) -> list[dict]:
    rows = []
    with tarfile.open(path) as tar:
        names = [n for n in tar.getnames() if re.search(r"(^|/)test/[^/.][^/]*\.csv$", n)]
        for name in sorted(names):
            f = tar.extractfile(name)
            assert f
            subject = Path(name).stem.removesuffix("_test")
            text = io.StringIO(f.read().decode("utf-8"), newline="")
            rows += [(subject, i, r) for i, r in enumerate(csv.reader(text))]
    bad = [r for *_, r in rows if len(r) != 6 or r[5] not in "ABCD"]
    if bad or len({s for s, _, _ in rows}) != 57:
        raise SystemExit(f"{path} does not look like the MMLU data")
    return [
        {"id": f"mmlu-{s}-{i}", "task": "mmlu", "max_tokens": 4, "expect": r[5],
         "grammar": 'root ::= "A" | "B" | "C" | "D"',
         "prompt": f"This is a multiple choice question about {s.replace('_', ' ')}.\n\n{r[0]}\n"
                   + "\n".join(f"{k}. {v}" for k, v in zip("ABCD", r[1:5], strict=True))
                   + "\n\nAnswer with the letter of the correct choice only."}
        for s, i, r in random.Random(SEED).sample(rows, 200)
    ]  # fmt: skip


def lookup() -> list[dict]:
    """Ten questions about each of five made-up stock lists, spread evenly over the list."""
    r = random.Random(SEED)
    looks = ["brass", "steel", "copper", "white", "black", "small", "large", "spare"]
    kinds = ["hinge", "valve", "lamp", "cable", "gasket", "pump", "switch", "bolt"]
    out = []
    for n in range(LISTS):
        items = r.sample(range(1000, 10000), RECORDS)
        bays = r.sample([f"{a}{b}" for a in "ABCDEFGH" for b in range(100, 200)], RECORDS)
        text = "Here is a stock list.\n\n" + "\n".join(
            f"Item {i}: {r.choice(looks)} {r.choice(kinds)}, bay {b}, {r.randint(2, 99)} units"
            for i, b in zip(items, bays, strict=True)
        )
        for k in range(10):
            at = k * RECORDS // 10 + r.randrange(RECORDS // 10)
            question = f"In which bay is item {items[at]}? Answer with the bay only."
            out.append({"id": f"lookup-{n}-{at}", "task": "lookup", "max_tokens": 24,
                        "expect": bays[at], "prompt": f"{text}\n\n{question}"})  # fmt: skip
    return out


def correct(q: dict, answer: str) -> bool:
    if q["task"] == "mmlu":
        return answer.strip()[:1] == q["expect"]
    if q["task"] == "lookup":
        return re.findall(r"\b[A-Z]\d{3}\b", answer) == [q["expect"]]
    number = r"-?\d[\d,]*(?:\.\d+)?"
    marked = re.split(r"answer\s*:", answer, flags=re.I)
    # The number right after the last "Answer:", or else the last number in the text.
    after = re.findall(number, marked[-1]) if len(marked) > 1 else []
    found = after[:1] or re.findall(number, answer)[-1:]
    return bool(found) and float(found[0].replace(",", "")) == float(q["expect"])


def options(path: Path, kv: str | None) -> list[str]:
    """The fastest placement that the uncalibrated planner lets fit for this file and KV format."""
    if kv is None:
        return ["-c", str(CTX)]
    machine = hardware.detect()
    if not machine.gpu:
        raise SystemExit("no NVIDIA GPU found")
    speed = planner.Speed.from_bandwidth(
        hardware.gpu_bandwidth_gbps(machine.gpu.name), machine.ram_gbps
    )
    limits = planner.Limits(machine.gpu.free_mib, machine.ram_free_mib, min_kv="q4_0")
    plans = planner.search([gguf.load_local(path)], CTX, limits, speed, threads=machine.threads)
    best = max((p for p in plans if p.config.kv_type == kv), key=lambda p: p.tokens_per_s)
    return ["--fit", "off", *best.config.args()]


def all_options(out: Path, models: Path) -> dict[str, list[str]]:
    """The options of every setup, chosen once so that a resumed run uses the same ones."""
    saved = out / "options.json"
    if not saved.exists():
        chosen = {key: options(models / FILE.format(file), kv) for key, _, file, kv in SETUPS}
        saved.write_text(json.dumps(chosen, indent=1), "utf-8")
    return json.loads(saved.read_text("utf-8"))


def ask(q: dict) -> dict:
    body = {"messages": [{"role": "user", "content": q["prompt"]}], "max_tokens": q["max_tokens"],
            "temperature": 0, "seed": SEED, "cache_prompt": True}  # fmt: skip
    if "grammar" in q:
        body["grammar"] = q["grammar"]
    start = time.perf_counter()
    r = call("/v1/chat/completions", body)
    took = time.perf_counter() - start
    text = r["choices"][0]["message"].get("content") or ""
    return {"answer": text, "correct": correct(q, text), "seconds": took, "usage": r["usage"],
            "finish": r["choices"][0]["finish_reason"], "timings": r["timings"]}  # fmt: skip


def run(out: Path, models: Path) -> None:
    questions = json.loads((out / "questions.json").read_text("utf-8"))
    chosen = all_options(out, models)
    for key, label, file, kv in SETUPS:
        done = {a["id"] for a in read(out / "answers.jsonl") if a["setup"] == key}
        todo = [q for q in questions if q["id"] not in done]
        if not todo:
            continue
        print("==", key, label, len(todo), "questions", flush=True)
        path = models / FILE.format(file)
        gpu = hardware.detect(measure_ram=False).gpu
        free = gpu.free_mib if gpu else None
        cmd = [engine.find("llama-server"), "-m", str(path), "-np", "1", "--host", "127.0.0.1",
               "--port", str(PORT), *chosen[key]]  # fmt: skip
        watch = PeakVram()
        watch.start()
        begin = time.time()
        with tempfile.TemporaryFile() as log:
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                wait_ready(p)
                load = time.time() - begin
                with (out / "answers.jsonl").open("a", encoding="utf-8") as f:
                    for q in todo:
                        row = {"setup": key, "id": q["id"], "task": q["task"],
                               "expect": q["expect"], "time": time.time(), **ask(q)}  # fmt: skip
                        f.write(json.dumps(row) + "\n")
                        f.flush()
            finally:
                if p.poll() is None:
                    p.terminate()  # only the server started above
                p.wait(60)
                peak = watch.stop()
            log.seek(0)
            text = log.read().decode("utf-8", "replace")
        used = engine.gpu_buffers_mib(text)
        row = {"setup": key, "label": label, "file": file, "kv": kv, "cmd": cmd, "begin": begin,
               "end": time.time(), "load_seconds": load, "questions": len(todo),
               "on_battery": hardware.on_battery(), "vram_free_mib": free, "vram_used_mib": peak,
               "gpu_buffers_mib": used, "spilled": overflowed(used, free, peak)}  # fmt: skip
        with (out / "setups.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% interval for a share."""
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


def mcnemar(a: list[bool], b: list[bool]) -> float:
    """Exact two-sided p-value for paired answers."""
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n = only_a + only_b
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


def report(out: Path) -> None:
    questions = json.loads((out / "questions.json").read_text("utf-8"))
    said = {(a["setup"], a["id"]): a for a in read(out / "answers.jsonl")}
    summary = []
    for key, label, file, kv in SETUPS:
        for task in ("gsm8k", "mmlu", "lookup"):
            ids = [q["id"] for q in questions if q["task"] == task]
            rows = [said[key, i] for i in ids if (key, i) in said]
            if len(rows) < len(ids):
                print(f"{key} {task}: {len(rows)} of {len(ids)} answered")
                continue
            right = [r["correct"] for r in rows]
            base = [said["planner", i]["correct"] for i in ids if ("planner", i) in said]
            seconds = sum(r["seconds"] for r in rows)
            summary.append({
                "setup": key, "label": label, "file": file, "kv": kv, "task": task,
                "n": len(ids), "correct": sum(right), "interval": wilson(sum(right), len(ids)),
                "p_against_planner": mcnemar(right, base) if len(base) == len(ids) else None,
                "seconds": seconds, "correct_per_hour": 3600 * sum(right) / seconds,
                "cut_off": sum(r["finish"] == "length" for r in rows),
                "tokens_out": sum(r["usage"]["completion_tokens"] for r in rows),
            })  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1), "utf-8")
    print("| Setup | Task | Correct | 95% interval | p | Minutes | Correct per hour | Cut off |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in summary:
        low, high = s["interval"]
        p = "" if s["p_against_planner"] is None else f"{s['p_against_planner']:.2f}"
        score = f"{s['correct']} of {s['n']} | {low:.0%} to {high:.0%}"
        print(f"| {s['label']} | {s['task']} | {score} | {p} | {s['seconds'] / 60:.1f} "
              f"| {s['correct_per_hour']:.0f} | {s['cut_off']} |")  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    for what, more in (("prepare", ["gsm8k", "mmlu"]), ("run", ["models"]), ("report", [])):
        s = sub.add_parser(what)
        for name in ["out", *more]:
            s.add_argument(name, type=Path)
    a = p.parse_args()
    if a.what == "prepare":
        a.out.mkdir(parents=True, exist_ok=True)
        questions = gsm8k(a.gsm8k) + mmlu(a.mmlu) + lookup()
        (a.out / "questions.json").write_text(json.dumps(questions, indent=1), "utf-8")
        print(len(questions), "questions")
    elif a.what == "run":
        run(a.out, a.models)
    else:
        report(a.out)


if __name__ == "__main__":
    main()
