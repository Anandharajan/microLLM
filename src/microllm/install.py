"""Install the llama.cpp build that microLLM was tested with.

The release and the SHA-256 of every archive are fixed in data/llama.json, so a changed or damaged
download is refused. Nothing outside microLLM's own folder is touched.
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from . import hardware
from .engine import EngineError
from .store import _data, home

# CUDA 13 needs driver 580, and it no longer supports cards before compute capability 7.5.
CUDA13_DRIVER, CUDA13_CARD = 580, 7.5
CUDA12_DRIVER = 528


def _number(text: str) -> float:
    try:
        return float(".".join(text.strip().split(".")[:2]))
    except ValueError:
        return 0.0


def compute_capability() -> float:
    """The CUDA generation of the first GPU, such as 6.1; 0 when the driver does not tell."""
    smi = hardware.nvidia_smi()
    if not smi:
        return 0.0
    out = hardware._run([smi, "--query-gpu=compute_cap", "--format=csv,noheader"])
    return _number(out.splitlines()[0]) if out.strip() else 0.0


def choose(system: str, machine: str, gpu: hardware.GPU | None, capability: float) -> str:
    """The key in data/llama.json for this computer."""
    arm = machine.lower() in ("arm64", "aarch64")
    os_name = {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}.get(system)
    if not os_name or (os_name == "macos" and not arm):
        raise EngineError(
            f"There is no ready-made llama.cpp for {system} {machine} here. Build it from "
            "https://github.com/ggml-org/llama.cpp and set MICROLLM_LLAMA_DIR to its folder."
        )
    key = f"{os_name}-{'arm64' if arm else 'x64'}"
    if gpu and not arm:
        driver = _number(gpu.driver)
        if driver >= CUDA13_DRIVER and capability >= CUDA13_CARD:
            return key + "-cuda13"
        if driver >= CUDA12_DRIVER:
            return key + "-cuda12"
    return key


def _download(url: str, sha256: str, target: Path, size: int, say) -> None:
    for attempt in range(3):
        try:
            digest, done, shown = hashlib.sha256(), 0, 0.0
            with urllib.request.urlopen(url, timeout=60) as r, target.open("wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
                    digest.update(block)
                    done += len(block)
                    if time.time() - shown > 0.5 and sys.stdout.isatty():
                        shown = time.time()
                        print(f"\r  {done / 1e6:.0f} of {size / 1e6:.0f} MB", end="", flush=True)
            if sys.stdout.isatty():
                print("\r" + " " * 30 + "\r", end="")
            if digest.hexdigest() == sha256:
                return
            problem = "its checksum does not match"
        except (OSError, urllib.error.URLError) as e:
            problem = str(e)
        say(f"  Download failed: {problem}.{' Trying again.' * (attempt < 2)}")
        time.sleep(2 * attempt)
    raise EngineError(f"Could not download {url}")


def _unpack(archive: Path, target: Path) -> None:
    """Unpack so that the programs end up directly in target, whatever the archive's top folder."""
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        if archive.name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(tmp)
        else:
            with tarfile.open(archive) as t:
                safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
                t.extractall(tmp, **safe)
        source = Path(tmp)
        inside = list(source.iterdir())
        if len(inside) == 1 and inside[0].is_dir():
            source = inside[0]
        shutil.copytree(source, target, symlinks=True, dirs_exist_ok=True)


def _check(folder: Path) -> None:
    exe = folder / ("llama-server.exe" if os.name == "nt" else "llama-server")
    try:
        r = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=120)
        ok, text = r.returncode == 0, (r.stderr or r.stdout).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        ok, text = False, str(e)
    if not ok:
        hint = ""
        if os.name == "nt":
            hint = (
                "\nWindows may lack the Visual C++ runtime. Install it from "
                "https://aka.ms/vs/17/release/vc_redist.x64.exe and run 'microllm setup' again."
            )
        raise EngineError(f"llama.cpp was downloaded but does not start: {text[-500:]}{hint}")


def install(cpu: bool = False, say=print) -> Path:
    """Download, check and unpack llama.cpp into microLLM's folder; returns that folder."""
    found = hardware.gpus()
    gpu = found[0] if found and not cpu else None
    key = choose(platform.system(), platform.machine(), gpu, compute_capability() if gpu else 0.0)
    release = _data("llama.json")
    files = release["builds"][key]
    if gpu and "cuda" not in key:
        say(f"The driver of your {gpu.name} is too old for llama.cpp, so this installs the CPU")
        say("version. Update the NVIDIA driver and run 'microllm setup --force' to use the GPU.")
    size = sum(f["bytes"] for f in files)
    target = home() / "llama.cpp"
    say(f"Downloading llama.cpp {release['tag']} ({key}, {size / 1e6:.0f} MB) to {target}")
    fresh = Path(tempfile.mkdtemp(prefix="llama-", dir=home()))
    try:
        for f in files:
            archive = fresh.parent / f"{fresh.name}-{f['name']}"
            try:
                _download(f"{release['url']}/{f['name']}", f["sha256"], archive, f["bytes"], say)
                _unpack(archive, fresh)
            finally:
                archive.unlink(missing_ok=True)
        _check(fresh)
        if target.exists():
            shutil.rmtree(target)
        for wait in (1, 3, 10, 0):
            try:
                fresh.rename(target)
                break
            except PermissionError:  # a Windows virus scanner may still hold the new files
                if not wait:
                    raise
                time.sleep(wait)
    finally:
        shutil.rmtree(fresh, ignore_errors=True)
    say("llama.cpp is ready.")
    return target
