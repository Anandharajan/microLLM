"""Find and drive an unmodified llama.cpp build."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Iterator
from pathlib import Path

from .planner import Config
from .store import home

INSTALL_HELP = """llama.cpp was not found.

Run 'microllm setup' to install it. To use your own build instead, get one from https://github.com/ggml-org/llama.cpp/releases
  Windows + NVIDIA: the "win-cuda" zip and the matching "cudart" zip, unpacked together.
    Older cards such as the GTX 10 series and Quadro P series need the CUDA 12 build.
Then add the folder to PATH, or set MICROLLM_LLAMA_DIR to it."""


class EngineError(RuntimeError):
    pass


class OutOfMemory(EngineError):
    pass


def find(tool: str) -> str:
    exe = tool + (".exe" if os.name == "nt" else "")
    dirs = [os.environ.get("MICROLLM_LLAMA_DIR"), str(home() / "llama.cpp")]
    for d in filter(None, dirs):
        for p in (Path(d) / exe, Path(d) / "bin" / exe, Path(d) / "build" / "bin" / exe):
            if p.is_file():
                return str(p)
    found = shutil.which(tool)
    if not found:
        raise EngineError(INSTALL_HELP)
    return found


def model_args(source: str) -> list[str]:
    if source.startswith("hf:"):
        owner, repo, file = source[3:].split("/", 2)
        return ["-hf", f"{owner}/{repo}", "-hff", file]
    return ["-m", source]


_OOM = ("out of memory", "failed to allocate", "unable to allocate", "erroroutofdevicememory")


def looks_like_oom(log: str) -> bool:
    low = log.lower()
    return any(s in low for s in _OOM)


def _help(exe: str) -> str:
    r = subprocess.run([exe, "--help"], capture_output=True, text=True, errors="replace")
    return r.stdout + r.stderr


_BUFFER = re.compile(r"CUDA\d+\s+(model|KV|compute) buffer size\s*=\s*([\d.]+) MiB")


def gpu_buffers_mib(log: str) -> float | None:
    """GPU memory llama.cpp says it allocated, or None when the log does not tell.

    Windows drivers move what does not fit into slow shared memory instead of failing, so this
    is the only reliable sign that a setting is too large.
    """
    parts = log.split("constructing llama_context")
    model = sum(float(v) for kind, v in _BUFFER.findall(log) if kind == "model")
    context = max(
        sum(float(v) for kind, v in _BUFFER.findall(part) if kind != "model") for part in parts
    )
    return model + context or None


class Server:
    """A llama-server process. Use as a context manager so it is always stopped."""

    def __init__(
        self,
        config: Config,
        host: str = "127.0.0.1",
        port: int = 8080,
        free_mib: int | None = None,  # GPU memory free before loading, to notice spilling
        options: list[str] | None = None,  # llama-server options to use instead of the plan's
    ):
        self.free_mib = free_mib
        self.config, self.host, self.port = config, host, port
        self.url = f"http://{host}:{port}"
        self.log: deque[str] = deque(maxlen=400)
        exe = find("llama-server")
        known = _help(exe)
        extra = ["-np", "1"]
        if options is None and "--fit " in known:
            extra += ["--fit", "off"]  # the plan already fixes placement
        if "--no-mmproj" in known:
            extra += ["--no-mmproj"]
        self.cmd = [exe, *model_args(config.source),
                    *(config.args() if options is None else options), *extra,
                    "--host", host, "--port", str(port)]  # fmt: skip
        self.proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> Server:
        self._require_free_port()
        self.proc = subprocess.Popen(
            self.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace",
        )  # fmt: skip
        threading.Thread(target=self._drain, daemon=True).start()
        try:
            self._wait_ready()
            used = gpu_buffers_mib("".join(self.log))
            if self.free_mib and used and used > self.free_mib:
                raise OutOfMemory(f"the model needs {used:.0f} MiB of GPU memory")
        except BaseException:
            self.stop()
            raise
        return self

    def _require_free_port(self) -> None:
        import socket

        with socket.socket() as s:
            if s.connect_ex((self.host, self.port)) == 0:
                raise EngineError(f"port {self.port} is already in use; choose another with --port")

    def _drain(self) -> None:
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            self.log.append(line)

    def _wait_ready(self) -> None:
        assert self.proc
        while self.proc.poll() is None:
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass  # still loading or downloading
            time.sleep(0.25)
        time.sleep(0.2)  # let the reader thread collect the last lines
        log = "".join(self.log)
        kind = OutOfMemory if looks_like_oom(log) else EngineError
        raise kind("llama-server stopped while loading:\n" + "".join(list(self.log)[-15:]))

    def __exit__(self, *_: object) -> None:
        self.stop()

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def chat(self, messages: list[dict], max_tokens: int = -1) -> Iterator[tuple[str, dict]]:
        """Yield (text, timings); timings is empty until the final item."""
        body = {"messages": messages, "stream": True, "max_tokens": max_tokens}
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise EngineError(str(event["error"].get("message", event["error"])))
                delta = (event.get("choices") or [{}])[0].get("delta", {})
                text = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                yield text, event.get("timings", {})

    def generate(self, prompt: str, tokens: int) -> dict:
        """Generate exactly this many tokens and return llama-server's timings."""
        body = {"prompt": prompt, "n_predict": tokens, "temperature": 0, "ignore_eos": True,
                "cache_prompt": False}  # fmt: skip
        req = urllib.request.Request(
            f"{self.url}/completion",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)["timings"]


def bench(config: Config, depth: int, prompt: int, gen: int, repeats: int) -> list[dict]:
    """Run llama-bench for one configuration and return its raw JSON rows."""
    cmd = [
        find("llama-bench"), *model_args(config.source),
        "-ngl", str(config.gpu_layers), "-ncmoe", str(config.cpu_moe_layers),
        "-ctk", config.kv_type, "-ctv", config.kv_type, "-ub", str(config.ubatch),
        "-fa", "on", "-p", str(prompt), "-n", str(gen), "-d", str(depth), "-r", str(repeats),
        "-o", "jsonl", "-v",
    ]  # fmt: skip
    if config.gpu_layers <= 0:
        cmd += ["-dev", "none"]
    if config.threads:
        cmd += ["-t", str(config.threads)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        kind = OutOfMemory if looks_like_oom(r.stderr) else EngineError
        raise kind("llama-bench failed:\n" + r.stderr[-1500:])
    rows = parse_bench(r.stdout)
    for row in rows:
        row["gpu_buffers_mib"] = gpu_buffers_mib(r.stderr)
    return rows


def parse_bench(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]
