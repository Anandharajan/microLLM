"""Baselines on one GGUF with the same lengths as the sweep: depth 3072, prompt 512, 64 generated.

usage: python baseline.py <outdir> <gguf> <text file> <label> server <llama-server args...>
       python baseline.py <outdir> <gguf> <text file> <label> ollama

server: request A fills 3072 tokens, request B sends the same 3072 plus 512 new ones and generates
64, so B's timings match the sweep's prompt and generation tests. Real text is used, because an
expert cache depends on which experts the text needs. llama-bench uses random tokens instead.
ollama: the API reports the whole prompt at once, so its prompt speed covers about 3584 tokens.
One label per call, so calls stay short. Refuses to time anything on battery.
"""

import ctypes, datetime, json, os, pathlib, subprocess, sys, threading, time, urllib.request

ROOT = pathlib.Path(r"C:\microllm-bench")
OUT, MODEL, TEXT, LABEL, KIND = (
    pathlib.Path(sys.argv[1]),
    sys.argv[2],
    sys.argv[3],
    sys.argv[4],
    sys.argv[5],
)
EXTRA = sys.argv[6:]
OUT.mkdir(parents=True, exist_ok=True)
PORT, REPS = 18182, 3


class Mem(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("total", "avail", "a", "b", "c", "d", "e")
    ]


class Power(ctypes.Structure):
    _fields_ = [
        ("ac", ctypes.c_ubyte),
        ("flag", ctypes.c_ubyte),
        ("pct", ctypes.c_ubyte),
        ("saver", ctypes.c_ubyte),
        ("life", ctypes.c_ulong),
        ("full", ctypes.c_ulong),
    ]


def free_ram():
    m = Mem()
    m.len = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail // 2**20


def on_ac():
    p = Power()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
    return p.ac == 1


def vram():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    return int(r.stdout.split()[0])


def call(url, body=None, timeout=600):
    req = urllib.request.Request(
        url,
        json.dumps(body).encode() if body is not None else None,
        {"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def server(row):
    base = f"http://127.0.0.1:{PORT}"
    cmd = [
        str(ROOT / "llama-b13718" / "llama-server.exe"),
        "-m",
        MODEL,
        "-c",
        "3712",
        "-np",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        *EXTRA,
    ]
    row["cmd"] = cmd
    with open(OUT / f"{LABEL}.log", "wb") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            t0 = time.time()
            while True:
                if p.poll() is not None:
                    row["status"] = f"server exited with code {p.returncode}"
                    return
                if time.time() - t0 > 240:
                    row["status"] = "load timeout after 240 s"
                    return
                try:
                    urllib.request.urlopen(base + "/health", timeout=2)
                    break
                except Exception:
                    time.sleep(0.5)
            text = pathlib.Path(TEXT).read_text(encoding="utf-8")[:200000]
            tok = call(base + "/tokenize", {"content": text})["tokens"]
            for i in range(REPS):
                part = tok[i * 3584 : (i + 1) * 3584]
                assert len(part) == 3584
                opt = {"temperature": 0, "ignore_eos": True, "cache_prompt": True}
                call(base + "/completion", {"prompt": part[:3072], "n_predict": 0, **opt})
                r = call(base + "/completion", {"prompt": part, "n_predict": 64, **opt})
                row["timings"].append(r["timings"])
            row["status"] = "ok"
        finally:
            if p.poll() is None:
                p.terminate()  # only the server started above
            p.wait(30)


def ollama(row):
    api = "http://127.0.0.1:11434"
    name = "microllm-bench-olmoe-q4km"
    if not any(m["name"].startswith(name) for m in call(api + "/api/tags")["models"]):
        mf = OUT / "Modelfile"
        mf.write_text(f"FROM {MODEL}\n", encoding="utf-8")
        c = subprocess.run(["ollama", "create", name, "-f", str(mf)], capture_output=True)
        (OUT / "ollama-create.log").write_bytes(c.stdout + c.stderr)
        if c.returncode:
            row["status"] = "ollama create failed"
            return
    words = pathlib.Path(TEXT).read_text(encoding="utf-8")[:200000].split()
    row["cmd"] = (
        f"POST /api/generate model={name} raw num_predict=64 temperature=0, other options default"
    )
    for i in range(REPS + 1):
        r = call(
            api + "/api/generate",
            {
                "model": name,
                "raw": True,
                "stream": False,
                "prompt": " ".join(words[i * 2600 : (i + 1) * 2600]),
                "options": {"num_predict": 64, "temperature": 0},
            },
        )
        r.pop("context", None)
        r["warmup"] = i == 0
        row["timings"].append(r)
    row["ps"] = call(api + "/api/ps")
    call(api + "/api/generate", {"model": name, "keep_alive": 0})
    row["status"] = "ok"


if not on_ac():
    sys.exit("on battery: not timing anything")
row = {
    "label": LABEL,
    "kind": KIND,
    "model": MODEL,
    "time": datetime.datetime.now().astimezone().isoformat(),
    "free_ram_mib_before": free_ram(),
    "vram_before_mib": vram(),
    "status": None,
    "timings": [],
}
peak, stop = {"vram": 0, "ram": 1 << 60}, threading.Event()


def poll():
    while not stop.is_set():
        peak["vram"], peak["ram"] = max(peak["vram"], vram()), min(peak["ram"], free_ram())
        time.sleep(0.3)


t = threading.Thread(target=poll, daemon=True)
t.start()
try:
    (server if KIND == "server" else ollama)(row)
except Exception as e:
    row["status"] = f"{type(e).__name__}: {e}"
stop.set()
t.join()
row.update(peak_vram_mib=peak["vram"], min_free_ram_mib=peak["ram"], on_ac_after=on_ac())
with open(OUT / "baselines.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(row) + "\n")
print(json.dumps({k: v for k, v in row.items() if k != "ps"}, indent=1))
