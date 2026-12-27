"""Append time, battery, mains, power mode and GPU state to state.jsonl every 30 s. Reads only."""
import ctypes, datetime, json, pathlib, subprocess, time, winreg

LOG = pathlib.Path(r"C:\microllm-bench\results\run-kv\state.jsonl")
SMI = "clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active,memory.used,utilization.gpu"


class Battery(ctypes.Structure):  # SYSTEM_BATTERY_STATE
    _fields_ = [("ac", ctypes.c_ubyte), ("present", ctypes.c_ubyte), ("charging", ctypes.c_ubyte),
                ("discharging", ctypes.c_ubyte), ("spare", ctypes.c_ubyte * 4), ("max", ctypes.c_ulong),
                ("left", ctypes.c_ulong), ("rate", ctypes.c_long), ("time", ctypes.c_ulong),
                ("alert1", ctypes.c_ulong), ("alert2", ctypes.c_ulong)]


def sample():
    b = Battery()
    if ctypes.windll.powrprof.CallNtPowerInformation(5, None, 0, ctypes.byref(b), ctypes.sizeof(b)):
        raise OSError("battery state not available")
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes") as k:
        mode = winreg.QueryValueEx(k, "ActiveOverlayAcPowerScheme")[0]
    r = subprocess.run(["nvidia-smi", "--query-gpu=" + SMI, "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "ac": bool(b.ac),
            "charging": bool(b.charging), "discharging": bool(b.discharging), "mwh": b.left,
            "pct": round(100 * b.left / b.max, 2), "rate_mw": b.rate, "mode": mode,
            "gpu": dict(zip(SMI.split(","), [x.strip() for x in r.stdout.strip().split(",")]))}


if __name__ == "__main__":
    while True:
        try:
            row = sample()
        except Exception as e:
            row = {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "error": repr(e)}
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        time.sleep(30)
