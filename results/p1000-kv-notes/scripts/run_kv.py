"""Download the two Qwen3 files, verify them, wait for an empty GPU, then run and report test 2.

Safe to start again. Start it only after the other benchmark says that the GPU is free.
"""
import concurrent.futures, ctypes, datetime, hashlib, json, os, pathlib, subprocess, sys, threading, time, urllib.request

ROOT = pathlib.Path(r"C:\microllm-bench")
REPO, M, LOGS = ROOT / "microLLM-kv", ROOT / "models", ROOT / "results" / "run-kv"
LOGS.mkdir(parents=True, exist_ok=True)
PY = str(ROOT / "venv-kv" / "Scripts" / "python.exe")
TEXT = str(ROOT / "wikitext" / "wikitext-2-raw" / "wiki.test.raw")
ENV = {**os.environ, "MICROLLM_LLAMA_DIR": str(ROOT / "llama-b13718"), "PYTHONUTF8": "1"}
FILES = [("bartowski/Qwen_Qwen3-4B-GGUF", "Qwen_Qwen3-4B-Q4_K_M.gguf"),
         ("bartowski/Qwen_Qwen3-8B-GGUF", "Qwen_Qwen3-8B-Q4_K_M.gguf")]
OUT = "results/p1000-kv"


class Power(ctypes.Structure):
    _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("pct", ctypes.c_ubyte),
                ("saver", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]


def on_ac():
    p = Power()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
    return p.ac == 1


def note(file="events.jsonl", show=True, **k):
    row = json.dumps({"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "ac": on_ac(), **k})
    with open(LOGS / file, "a", encoding="utf-8") as f:
        f.write(row + "\n")
    if show:
        print(row, flush=True)


def gpu():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return [int(x) for x in r.stdout.strip().split(",")]


def fetch(item):
    repo, name = item
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/tree/main", headers={"User-Agent": "generic-client"})
    entry = next(x for x in json.load(urllib.request.urlopen(req, timeout=60)) if x["path"] == name)
    want, size, dest = entry["lfs"]["oid"], entry["size"], M / name
    for _ in range(60):
        if dest.exists() and dest.stat().st_size >= size:
            break
        subprocess.run(["curl.exe", "-sS", "-L", "--fail", "--speed-limit", "20000", "--speed-time", "60", "-C", "-",
                        "-o", str(dest), f"https://huggingface.co/{repo}/resolve/main/{name}"])
        time.sleep(3)
    with open(dest, "rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    note(event="download", file=name, bytes=dest.stat().st_size, sha256=got, ok=got == want)
    return got == want


def watch():
    while True:
        note("power.jsonl", False, gpu=gpu())
        time.sleep(30)


with concurrent.futures.ThreadPoolExecutor(2) as pool:
    if not all(pool.map(fetch, FILES)):
        sys.exit("a download does not match its published SHA-256")
quiet = 0
while quiet < 10:
    used = gpu()
    quiet = quiet + 1 if used[0] < 50 and used[1] < 15 and on_ac() else 0
    time.sleep(3)
note(event="gpu free", gpu=used)
threading.Thread(target=watch, daemon=True).start()
for name, args in (("run", ["run", OUT, str(M), TEXT]), ("report", ["report", OUT])):
    note(event=f"{name} start")
    with open(LOGS / f"{name}.log", "ab") as log:
        code = subprocess.run([PY, "experiments/kv_test.py", *args], cwd=REPO, env=ENV, stdout=log, stderr=subprocess.STDOUT).returncode
    note(event=f"{name} end", exit=code)
    if code:
        sys.exit(code)
