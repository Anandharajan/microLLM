"""Run the remaining frozen-commit measurements one after another; safe to start again.

Waits for the two downloads' HASH OK files, and for mains power before each stage.
Stage exit codes and power samples go to results/run2/. A failed stage is logged, not retried.
"""

import ctypes, datetime, json, os, pathlib, subprocess, sys, threading, time

ROOT = pathlib.Path(r"C:\microllm-bench")
REPO, M = ROOT / "microLLM-frozen", ROOT / "models"
PY = str(ROOT / "venv-frozen" / "Scripts" / "python.exe")
CLI = str(ROOT / "venv-frozen" / "Scripts" / "microllm.exe")
TEXT = str(ROOT / "wikitext" / "wikitext-2-raw" / "wiki.test.raw")
LOGS = ROOT / "results" / "run2"
LOGS.mkdir(parents=True, exist_ok=True)
Q4, Q3, Q8 = (str(M / f"OLMoE-1B-7B-0125-Instruct-{q}.gguf") for q in ("Q4_K_M", "Q3_K_M", "Q8_0"))
GR = str(M / "granite-4.0-h-tiny-Q4_K_M.gguf")
ENV = {**os.environ, "MICROLLM_LLAMA_DIR": str(ROOT / "llama-b13718"), "PYTHONUTF8": "1"}
O, G = "results/p1000-olmoe-2", "results/p1000-granite"


class Power(ctypes.Structure):
    _fields_ = [
        ("ac", ctypes.c_ubyte),
        ("flag", ctypes.c_ubyte),
        ("pct", ctypes.c_ubyte),
        ("saver", ctypes.c_ubyte),
        ("life", ctypes.c_ulong),
        ("full", ctypes.c_ulong),
    ]


def power():
    p = Power()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
    return p.ac == 1, p.pct


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def note(**k):
    k = {"time": now(), "ac": power()[0], **k}
    with open(LOGS / "stages.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(k) + "\n")
    print(json.dumps(k), flush=True)


def watch_power():
    while True:
        ac, pct = power()
        with open(LOGS / "power.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": now(), "ac": ac, "percent": pct}) + "\n")
        time.sleep(30)


def stage(name, cmd, env=None):
    while not power()[0]:
        time.sleep(10)
    note(stage=name, event="start", cmd=cmd)
    with open(LOGS / f"{name}.log", "ab") as log:
        code = subprocess.run(
            cmd, cwd=REPO, env=env or ENV, stdout=log, stderr=subprocess.STDOUT
        ).returncode
    note(stage=name, event="end", exit=code)
    return code


def pick(tag, model, out):
    """The planner's first plan with no stored calibration, then llama.cpp auto-fit."""
    done = set()
    f = REPO / out / "baselines.jsonl"
    if f.exists():
        done = {
            r["label"] for r in map(json.loads, f.open(encoding="utf-8")) if r["status"] == "ok"
        }
    if "planner-pick" not in done:
        home = LOGS / f"empty-home-{tag}-{int(time.time())}"
        home.mkdir()
        r = subprocess.run(
            [CLI, "plan", model, "-c", "3712", "--json"],
            cwd=REPO,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**ENV, "MICROLLM_HOME": str(home)},
        )
        (REPO / out / "planner-pick-plan.json").write_text(r.stdout, "utf-8")
        note(stage=f"{tag}-plan", event="end", exit=r.returncode, stderr=r.stderr[-500:])
        if r.returncode:
            return
        args = json.loads(r.stdout)["plans"][0]["args"]
        # microllm itself starts llama-server with --fit off
        stage(
            f"{tag}-planner-pick",
            [
                PY,
                str(ROOT / "scripts" / "baseline.py"),
                str(REPO / out),
                model,
                TEXT,
                "planner-pick",
                "server",
                "--fit",
                "off",
                *args,
            ],
        )
    for label, extra in (("auto-fit", []), ("auto-fit-margin128", ["-fitt", "128"])):
        if label not in done:
            stage(
                f"{tag}-{label}",
                [
                    PY,
                    str(ROOT / "scripts" / "baseline.py"),
                    str(REPO / out),
                    model,
                    TEXT,
                    label,
                    "server",
                    *extra,
                ],
            )


threading.Thread(target=watch_power, daemon=True).start()
need = [M / f"{pathlib.Path(p).name}.check.txt" for p in (Q8, GR)]
while not all(
    p.exists()
    and "HASH" in p.read_text("utf-16" if p.read_bytes()[:2] == b"\xff\xfe" else "utf-8-sig")
    for p in need
):
    time.sleep(3)
for p in need:
    t = p.read_text("utf-16" if p.read_bytes()[:2] == b"\xff\xfe" else "utf-8-sig")
    if "HASH OK" not in t:
        sys.exit("download failed its check: " + t)
note(stage="downloads", event="verified")


def gpu_used():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    return [int(x) for x in r.stdout.strip().split(",")]


# Another benchmark on this laptop gives way once it sees the line above. The sweep picks its
# placements from the free GPU memory it finds, so wait until the GPU has been empty for 30 s.
quiet = 0
while quiet < 10:
    used = gpu_used()
    quiet = quiet + 1 if used[0] < 50 and used[1] < 15 else 0
    time.sleep(3)
note(stage="gpu", event="free", used=used)
stage("olmoe-sweep", [PY, "experiments/sweep.py", O, Q4, Q3, Q8])
stage("olmoe-quality", [PY, "experiments/quality.py", O, TEXT, Q8, Q8, Q4, Q3, "--chunks", "20"])
stage("granite-sweep", [PY, "experiments/sweep.py", G, GR])
stage("olmoe-evaluate", [PY, "experiments/evaluate.py", O])
stage("granite-evaluate", [PY, "experiments/evaluate.py", G, "--calibrate-from", O])
pick("olmoe", Q4, O)
pick("granite", GR, G)
note(stage="all", event="finished")
