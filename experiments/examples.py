"""The traditional setup against microLLM's choice: speed, memory and example answers.

    python experiments/examples.py run results/p1000-examples results/p1000-kv MODELS_FOLDER TEXT
    python experiments/examples.py run results/p1000-examples results/p1000-kv MODELS_FOLDER TEXT \\
        --rest
    python experiments/examples.py report results/p1000-examples

The first command asks setups A, C and D, which is the comparison itself. The second one is optional
and adds setups B, E and A2 and the timing rounds.

The prompts, scoring, setups and settings below were fixed before any answer was generated. Every
answer is published, whichever setup it favours. A few answers illustrate; they do not measure
quality. That is what the KL divergence in the second test is for (docs/kv-test.md).

"run" needs the quality results of the second test, because the planner uses them. It continues
where it stopped.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import kv_test
from serve import PORT, call, wait_ready
from sweep import PeakVram, overflowed

from microllm import engine, hardware

HERE = Path(__file__).parent
MODEL, CTX = "Qwen_Qwen3-4B-Q4_K_M", 32768
MAX_TOKENS = 120
RECORDS = 1500  # about 31,600 tokens, so that the context is nearly full
FIRST = ["A", "C", "D"]  # asked first; the rest is a separate step
ROUNDS = 2  # of timing; the second one in reverse order


def stock() -> list[tuple[str, str, str]]:
    """Made-up records of (item number, text, bay). Numbers are random, so none can be guessed."""
    r = random.Random(1)
    looks = ["brass", "steel", "copper", "white", "black", "small", "large", "spare"]
    kinds = ["hinge", "valve", "lamp", "cable", "gasket", "pump", "switch", "bolt"]
    items = r.sample(range(1000, 10000), RECORDS)
    bays = r.sample(
        [f"{a}{n}" for a in "ABCDEFGHJKLMNPQRSTUVWXYZ" for n in range(100, 200)], RECORDS
    )
    return [
        (
            str(i),
            f"Item {i}: {r.choice(looks)} {r.choice(kinds)}, bay {bay}, {r.randint(2, 99)} units",
            bay,
        )
        for i, bay in zip(items, bays, strict=True)
    ]


def prompts() -> list[dict]:
    """Two short prompts, then four about one long list. Score: share of expected strings found."""
    rows = stock()
    text = "Here is a stock list.\n\n" + "\n".join(t for _, t, _ in rows) + "\n\n"

    def bay_of(name: str, place: str, i: int) -> dict:
        q = f"In which bay is item {rows[i][0]}? Answer with the bay only."
        return {"id": name, "source": f"generated list, answer {place}", "expect": [rows[i][2]],
                "context": text, "question": q}  # fmt: skip

    five = [rows[i] for i in (100, 450, 750, 1050, 1400)]
    return [
        {"id": "sky", "source": "written for this test", "expect": [],
         "question": "In two or three sentences, explain why the sky is blue."},
        {"id": "change", "source": "written for this test", "expect": ["16"],
         "question": "A pen costs 12 rupees. Meena buys 7 pens and pays with a 100 rupee note. "
                     "How much change does she get? Answer in one sentence."},
        bay_of("early", "near the start", 40),
        bay_of("middle", "in the middle", 755),
        bay_of("late", "near the end", 1460),
        {"id": "five", "source": "generated list, five answers spread over it",
         "expect": [i for i, _, _ in five], "context": text,
         "question": "Which items are in bays " + ", ".join(b for _, _, b in five)
                     + "? Answer with one line per bay: the bay, a colon and the item number."},
    ]  # fmt: skip


def setups(kv_results: Path, path: Path) -> list[tuple[str, str, list[str]]]:
    scored = {name: s for name, _, s in kv_test.CASES}[path.stem]
    loss = kv_test.losses(kv_results, path.stem, scored, CTX)
    pick = kv_test.picks(kv_results, path, CTX, loss)["joint"]
    default = ["-c", str(CTX)]

    def fit(kv: str) -> list[str]:  # the same options as in kv_test.py
        return ["-c", str(CTX), "-fitt", "128", "-ctk", kv, "-ctv", kv, "-fa", "on",
                "-fitc", str(CTX)]  # fmt: skip

    return [
        ("A", "llama.cpp defaults, f16 cache", default),
        ("B", "llama.cpp, 128 MiB margin, f16 cache", fit("f16")),
        ("C", "llama.cpp, 128 MiB margin, q8_0 cache", fit("q8_0")),
        ("D", f"microLLM's choice, {pick.kv_type} cache", ["--fit", "off", *pick.args()]),
        ("E", "llama.cpp, 128 MiB margin, q4_0 cache", fit("q4_0")),
        ("A2", "llama.cpp defaults again", default),  # how much changes without any change
    ]


def score(answer: str, expect: list[str]) -> float | None:
    return sum(e.lower() in answer.lower() for e in expect) / len(expect) if expect else None


def ask(p: dict) -> dict:
    body = {
        "messages": [{"role": "user", "content": p.get("context", "") + p["question"]}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "seed": 1,
        "cache_prompt": True,  # the list is read once for its four questions
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = call("/v1/chat/completions", body)
    text = r["choices"][0]["message"].get("content") or ""
    return {"answer": text, "score": score(text, p["expect"]), "usage": r["usage"],
            "finish": r["choices"][0]["finish_reason"], "timings": r["timings"]}  # fmt: skip


def serve(path: Path, options: list[str], log_file: Path) -> tuple[dict, list[dict]]:
    gpu = hardware.detect(measure_ram=False).gpu
    free = gpu.free_mib if gpu else None
    cmd = [engine.find("llama-server"), "-m", str(path), "-np", "1", "--host", "127.0.0.1",
           "--port", str(PORT), *options]  # fmt: skip
    watch = PeakVram()
    watch.start()
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(p)
            answers = [{"prompt": q["id"], **ask(q)} for q in prompts()]
        finally:
            if p.poll() is None:
                p.terminate()  # only the server started above
            p.wait(60)
            peak = watch.stop()
        log.seek(0)
        text = log.read().decode("utf-8", "replace")
    log_file.write_text(text, "utf-8")
    used = engine.gpu_buffers_mib(text)
    layers = re.findall(r"offloaded (\d+/\d+) layers", text)
    run = {"cmd": cmd, "vram_free_mib": free, "vram_used_mib": peak, "gpu_buffers_mib": used,
           "gpu_layers": layers[-1] if layers else None,
           "spilled": overflowed(used, free, peak)}  # fmt: skip
    return run, answers


def time_all(out: Path, path: Path, text: str, todo: list[tuple[str, str, list[str]]]) -> None:
    """serve.py on real text: the timing used in the second test, with one repeat per round."""
    log = out / "timing.jsonl"
    order = [s for i in range(ROUNDS) for s in (todo if i % 2 == 0 else todo[::-1])]
    for i, (key, _, options) in enumerate(order):
        label = f"{key} round {i // len(todo) + 1}"
        if any(r["label"] == label and not r["error"] for r in kv_test.read(log)):
            continue
        cmd = [sys.executable, str(HERE / "serve.py"), str(log), label, str(path), text, str(CTX),
               "--repeats", "1", "--", *options]  # fmt: skip
        subprocess.run(cmd, check=True)
        if kv_test.read(log)[-1]["error"]:
            raise SystemExit(f"{label} failed; see the end of {log}")


def run(out: Path, kv_results: Path, models: Path, text: str, rest: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts.json").write_text(json.dumps(prompts(), indent=1), "utf-8")
    done = {r["setup"] for r in kv_test.read(out / "setups.jsonl")}
    path = models / f"{MODEL}.gguf"
    todo = setups(kv_results, path)
    for key, label, options in todo:
        if key in done or (key in FIRST) == rest:
            continue
        print("==", key, label, flush=True)
        common = {"model": MODEL, "ctx": CTX, "setup": key, "label": label, "time": time.time()}
        result, answers = serve(path, options, out / f"server-{key}.log")
        with (out / "answers.jsonl").open("a", encoding="utf-8") as f:
            for q, a in zip(prompts(), answers, strict=True):
                row = {**common, "cmd": result["cmd"], "vram_used_mib": result["vram_used_mib"],
                       "source": q["source"], "question": q["question"], "expected": q["expect"],
                       "thinking": False, **a}  # fmt: skip
                f.write(json.dumps(row) + "\n")
        with (out / "setups.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({**common, **result}) + "\n")
        time.sleep(5)
    if rest:
        time_all(out, path, text, todo[:-1])  # without A2


def report(out: Path) -> None:
    rows = kv_test.read(out / "setups.jsonl")
    # An interrupted setup is asked again, so the last answer to each prompt counts.
    said = {(a["setup"], a["prompt"]): a for a in kv_test.read(out / "answers.jsonl")}
    timed = [r for r in kv_test.read(out / "timing.jsonl") if not r["error"]]
    print(
        "Tokens/s while answering is one run: all tokens of the answers about the list, divided by"
    )
    print("their total generation time.\n")
    print("| | Setup | Minutes to read the list | Tokens/s while answering "
          "| Tokens/s, by timing round | Peak GPU memory, MiB "
          "| Layers on the GPU | Score |")  # fmt: skip
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        runs = [t for t in timed if t["label"].split()[0] == r["setup"]]
        speeds = ", ".join(f"{t['timings'][0]['predicted_per_second']:.2f}" for t in runs)
        long = [said[r["setup"], p["id"]]["timings"] for p in prompts() if "context" in p]
        once = 1000 * sum(t["predicted_n"] for t in long) / sum(t["predicted_ms"] for t in long)
        read = long[0]["prompt_ms"] / 60000  # later questions reuse the list from the cache
        scores = [said[r["setup"], p["id"]]["score"] for p in prompts() if p["expect"]]
        memory = f"{r['vram_used_mib']}{' (spilled)' * bool(r['spilled'])}"
        print(f"| {r['setup']} | {r['label']} | {read:.1f} | {once:.2f} | {speeds or 'not timed'} "
              f"| {memory} | {r['gpu_layers']} | {sum(scores):g} of {len(scores)} |")  # fmt: skip
    for p in prompts():
        length = said[rows[0]["setup"], p["id"]]["usage"]["prompt_tokens"]
        print(f"\n### {p['id']}\n\n> {p['question']}\n\nPrompt: {length:,} tokens, {p['source']}.")
        if p["expect"]:
            print(f"Expected: {', '.join(p['expect'])}.")
        groups: dict[str, list[dict]] = {}
        for r in rows:
            a = said[r["setup"], p["id"]]
            groups.setdefault(a["answer"].strip(), []).append(a)
        for text, who in groups.items():
            note = "" if who[0]["score"] is None else f", score {who[0]['score']:g}"
            note += ", cut at the length limit" * (who[0]["finish"] == "length")
            print(f"\n**{', '.join(a['setup'] for a in who)}**{note}\n\n~~~\n{text}\n~~~")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("kv_results", type=Path)
    r.add_argument("models", type=Path)
    r.add_argument("text")
    r.add_argument("--rest", action="store_true", help="the optional second step")
    sub.add_parser("report").add_argument("out", type=Path)
    a = p.parse_args()
    run(a.out, a.kv_results, a.models, a.text, a.rest) if a.what == "run" else report(a.out)


if __name__ == "__main__":
    main()
