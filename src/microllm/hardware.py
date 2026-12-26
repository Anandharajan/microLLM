"""Detect the GPU, system memory and CPU using only the standard library."""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

MIB = 1 << 20

# Published peak memory bandwidth in GB/s. Used only until the machine is calibrated.
GPU_BANDWIDTH = {
    "quadro p1000": 80, "gtx 1050": 112, "gtx 1060": 192, "gtx 1070": 256, "gtx 1080": 320,
    "gtx 1650": 128, "gtx 1660": 192, "rtx 2060": 336, "rtx 2070": 448, "rtx 2080": 448,
    "rtx 3050": 224, "rtx 3060": 360, "rtx 3070": 448, "rtx 3080": 760, "rtx 3090": 936,
    "rtx 4060": 272, "rtx 4070": 504, "rtx 4080": 716, "rtx 4090": 1008,
}  # fmt: skip


@dataclass
class GPU:
    index: int
    name: str
    total_mib: int
    free_mib: int
    driver: str = ""


@dataclass
class Machine:
    os: str
    cpu: str
    threads: int  # physical cores where known
    ram_total_mib: int
    ram_free_mib: int
    ram_gbps: float
    gpu: GPU | None
    on_battery: bool | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def _run(cmd: list[str], timeout: float = 15) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout if r.returncode == 0 else ""


def nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt":
        p = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        return str(p) if p.exists() else None
    return None


def parse_gpus(text: str) -> list[GPU]:
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5 and parts[0].isdigit() and parts[2].isdigit() and parts[3].isdigit():
            gpus.append(GPU(int(parts[0]), parts[1], int(parts[2]), int(parts[3]), parts[4]))
    return gpus


def gpus() -> list[GPU]:
    smi = nvidia_smi()
    if not smi:
        return []
    fields = "index,name,memory.total,memory.free,driver_version"
    return parse_gpus(_run([smi, f"--query-gpu={fields}", "--format=csv,noheader,nounits"]))


def ram_mib() -> tuple[int, int]:
    """Total and available system memory in MiB."""
    if os.name == "nt":

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong)
                for n in ("total", "avail", "tpage", "apage", "tvirt", "avirt", "ext")
            ]

        s = Status()
        s.length = ctypes.sizeof(s)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            return s.total // MIB, s.avail // MIB
        return 0, 0
    info = Path("/proc/meminfo")
    if info.exists():
        kb = dict(re.findall(r"^(\w+):\s+(\d+) kB", info.read_text(), re.M))
        total = int(kb.get("MemTotal", 0))
        return total // 1024, int(kb.get("MemAvailable", total)) // 1024
    total = int(_run(["sysctl", "-n", "hw.memsize"]).strip() or 0)
    return total // MIB, total // 2 // MIB


def physical_cores() -> int:
    logical = os.cpu_count() or 1
    if os.name == "nt":
        out = _run(
            [
                "powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum",
            ]
        )  # fmt: skip
        return int(out) if out.strip().isdigit() else max(1, logical // 2)
    info = Path("/proc/cpuinfo")
    if info.exists():
        text = info.read_text()
        pairs = set(re.findall(r"physical id\s*:\s*(\d+).*?core id\s*:\s*(\d+)", text, re.S))
        if pairs:
            return min(len(pairs), logical)
    out = _run(["sysctl", "-n", "hw.physicalcpu"]).strip()
    return int(out) if out.isdigit() else logical


def on_battery() -> bool | None:
    if os.name == "nt":

        class Power(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ubyte) for n in ("ac", "flag", "pct", "saver")] + [
                ("life", ctypes.c_ulong),
                ("full", ctypes.c_ulong),
            ]

        p = Power()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p)) and p.ac in (0, 1):
            return p.ac == 0
        return None
    for supply in Path("/sys/class/power_supply").glob("*/online"):
        try:
            return supply.read_text().strip() == "0"
        except OSError:
            continue
    return None


def ram_bandwidth_gbps(size: int = 128 * MIB, repeats: int = 4) -> float:
    """Single-threaded copy speed, counting the bytes read and the bytes written."""
    src, dst = bytearray(size), bytearray(size)
    view = memoryview(dst)
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        view[:] = src
        best = min(best, time.perf_counter() - t)
    return 2 * size / best / 1e9


def gpu_bandwidth_gbps(name: str) -> float:
    low = name.lower()
    hits = [k for k in GPU_BANDWIDTH if k in low]
    return float(GPU_BANDWIDTH[max(hits, key=len)]) if hits else 200.0


def detect(gpu_index: int = 0, measure_ram: bool = True) -> Machine:
    total, free = ram_mib()
    found = {g.index: g for g in gpus()}
    return Machine(
        os=f"{platform.system()} {platform.release()}",
        cpu=platform.processor() or platform.machine(),
        threads=physical_cores(),
        ram_total_mib=total,
        ram_free_mib=free,
        ram_gbps=round(ram_bandwidth_gbps(), 1) if measure_ram else 20.0,
        gpu=found.get(gpu_index),
        on_battery=on_battery(),
    )
