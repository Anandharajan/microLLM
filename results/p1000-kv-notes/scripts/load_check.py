"""Load the GPU with Qwen3-4B (output thrown away) and report whether the clock holds. Changes nothing."""
import json, pathlib, subprocess, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from log_state import sample

ROOT = pathlib.Path(r"C:\microllm-bench")


def free():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split(",")]


def check(mode, seconds=180, step=10):
    """(passed, samples): clock >= 1400 MHz without a power cap in every sample, battery not falling."""
    p = subprocess.Popen([str(ROOT / "llama-b13718" / "llama-bench.exe"), "-m", str(ROOT / "models" / "Qwen_Qwen3-4B-Q4_K_M.gguf"),
                          "-ngl", "37", "-fa", "on", "-p", "512", "-n", "64", "-d", "3520", "-r", "1000", "-t", "6"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    seen, ok = [], True
    try:
        time.sleep(20)  # loading
        first = sample()["mwh"]
        end = time.time() + seconds
        while time.time() < end or not seen:
            s = sample()
            g = s["gpu"]
            good = (p.poll() is None and int(g["clocks.sm"]) >= 1400 and not int(g["clocks_event_reasons.active"], 16) & 4
                    and s["ac"] and not s["discharging"] and s["mwh"] >= first and s["mode"] == mode)
            ok &= good
            seen.append((s["time"][11:19], int(g["clocks.sm"]), g["clocks_event_reasons.active"][-2:], g["temperature.gpu"], g["utilization.gpu"], s["pct"], s["mode"][:8], good))
            time.sleep(step)
    finally:
        if p.poll() is None:
            p.kill()  # only the load started above
        p.wait(60)
    for _ in range(12):
        time.sleep(5)
        if free()[0] == 4004:
            break
    return ok and free()[0] == 4004, seen, free()


if __name__ == "__main__":
    ok, seen, f = check(sample()["mode"], int(sys.argv[1]) if len(sys.argv) > 1 else 180)
    print(*seen, sep="\n")
    print("PASSED" if ok else "FAILED", "free/used MiB", f)
