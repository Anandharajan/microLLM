"""The model catalog, measured quality table, header cache and this machine's calibration."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, replace
from importlib import resources
from pathlib import Path

from .gguf import ModelInfo, load_local, load_remote
from .planner import Config, Speed, calibrate


def home() -> Path:
    p = Path(os.environ.get("MICROLLM_HOME") or Path.home() / ".microllm")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _data(name: str) -> dict:
    return json.loads(resources.files("microllm").joinpath("data", name).read_text("utf-8"))


def catalog() -> dict:
    return _data("catalog.json")["models"]


def quality_table() -> dict[tuple[str, str], float]:
    return {(e["file"], e["kv"]): e["kld"] for e in _data("quality.json")["entries"]}


def load_hf(repo: str, file: str, tier: int = 0) -> ModelInfo:
    key = hashlib.sha256(f"{repo}/{file}".encode()).hexdigest()[:24]
    cache = home() / "headers" / f"v3-{key}.json"
    if cache.exists():
        try:
            return ModelInfo(**{**json.loads(cache.read_text("utf-8")), "tier": tier})
        except (ValueError, TypeError):
            pass  # written by another version; read the header again
    info = load_remote(repo, file)
    info.tier = tier
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(asdict(info)), "utf-8")
    return info


def _seen_path() -> Path:
    return home() / "downloaded.json"


def is_downloaded(source: str) -> bool:
    """Whether microLLM has run this Hugging Face file before, or it is a local file."""
    if not source.startswith("hf:"):
        return True
    p = _seen_path()
    return p.exists() and source in json.loads(p.read_text("utf-8"))


def mark_downloaded(source: str) -> None:
    if not is_downloaded(source):
        p = _seen_path()
        seen = json.loads(p.read_text("utf-8")) if p.exists() else []
        p.write_text(json.dumps([*seen, source]), "utf-8")


def resolve(name: str, max_gb: float | None = None) -> list[ModelInfo]:
    """Turn a catalog name, a local path or ``owner/repo/file.gguf`` into weight files."""
    models = catalog()
    if name in models:
        entry = models[name]
        files = [f for f, gb in entry["files"].items() if max_gb is None or gb <= max_gb]
        return [load_hf(entry["repo"], f, entry["tier"]) for f in files]
    path = Path(name).expanduser()
    if path.is_file():
        return [load_local(path)]
    parts = name.replace("\\", "/").split("/")
    if len(parts) >= 3 and name.endswith(".gguf") and not path.is_absolute():
        return [load_hf("/".join(parts[:2]), "/".join(parts[2:]))]
    raise FileNotFoundError(
        f"'{name}' is not a catalog model, a local GGUF file, or owner/repo/file.gguf"
    )


def _samples_path() -> Path:
    return home() / "calibration.json"


def load_samples() -> list[dict]:
    p = _samples_path()
    try:
        return json.loads(p.read_text("utf-8")) if p.exists() else []
    except ValueError:
        return []


def add_samples(new: list[dict]) -> None:
    merged = {json.dumps([s["gpu"], s["config"], s["depth"]], sort_keys=True): s
              for s in load_samples() + new}  # fmt: skip
    _samples_path().write_text(json.dumps(list(merged.values()), indent=1), "utf-8")


def calibrated_speed(prior: Speed, gpu: str, arch: str) -> Speed:
    """Refit the speed model from the measurements stored for this GPU.

    Constants do not carry over between architectures, so measurements of the same one are used
    alone when there are any. Otherwise the result is still marked as not calibrated.
    """
    rows = [
        (ModelInfo(**s["model"]), Config(**s["config"]), s["tps"], s["depth"])
        for s in load_samples()
        if s["gpu"] == gpu
    ]
    same = [r for r in rows if r[0].arch == arch]
    speed = calibrate(same or rows, prior)
    return speed if same else replace(speed, calibrated=False)
