"""Read the header of a GGUF file, locally or over HTTP, without loading any weights.

Only metadata and the tensor table are read, so a plan can be made before the model is
downloaded. Tensor sizes come from the offsets in the file, which keeps this independent of
the many quantization formats.
"""

from __future__ import annotations

import re
import struct
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

MAGIC = b"GGUF"
_SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
    10: "<Q", 11: "<q", 12: "<d",
}  # fmt: skip
_STRING, _ARRAY = 8, 9
_LAYER = re.compile(r"^blk\.(\d+)\.(.+)$")
_SPLIT = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
MAX_KEPT_ARRAY = 4096


class GGUFError(ValueError):
    pass


class HTTPFile:
    """A minimal read-only file over HTTP range requests, for reading headers."""

    def __init__(self, url: str, chunk: int = 4 << 20, timeout: float = 30):
        self.url, self.chunk, self.timeout = url, chunk, timeout
        self.pos = 0
        self.buf = b""
        self.buf_start = 0
        self.size = 0
        self._fill(0, 1)

    def _fill(self, start: int, need: int) -> None:
        end = start + max(need, self.chunk) - 1
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "microllm"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            total = r.headers.get("Content-Range", "").rpartition("/")[2]
            if r.status != 206 or not total.isdigit():
                raise GGUFError(f"server does not support partial reads: {self.url}")
            self.size = int(total)
            self.buf, self.buf_start = r.read(), start

    def read(self, n: int) -> bytes:
        out = b""
        while len(out) < n and self.pos < self.size:
            off = self.pos - self.buf_start
            if not 0 <= off < len(self.buf):
                self._fill(self.pos, n - len(out))
                off = 0
            part = self.buf[off : off + n - len(out)]
            if not part:
                break
            out += part
            self.pos += len(part)
        return out

    def tell(self) -> int:
        return self.pos

    def close(self) -> None:
        pass


@dataclass
class Header:
    meta: dict[str, Any]
    tensors: dict[str, int]  # name -> bytes, including alignment padding
    params: int = 0


def _exact(f: Any, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise GGUFError("file ends inside the GGUF header")
    return data


def _scalar(f: Any, fmt: str) -> Any:
    return struct.unpack(fmt, _exact(f, struct.calcsize(fmt)))[0]


def _string(f: Any) -> str:
    n = _scalar(f, "<Q")
    if n > 1 << 30:
        raise GGUFError("unreasonable string length; the file is probably corrupt")
    return _exact(f, n).decode("utf-8", "replace")


def _value(f: Any, kind: int) -> Any:
    if kind in _SCALARS:
        return _scalar(f, _SCALARS[kind])
    if kind == _STRING:
        return _string(f)
    if kind == _ARRAY:
        item, count = _scalar(f, "<I"), _scalar(f, "<Q")
        if item in _SCALARS:
            fmt = _SCALARS[item]
            raw = _exact(f, struct.calcsize(fmt) * count)
            if count > MAX_KEPT_ARRAY:
                return ArrayInfo(count)
            return [v[0] for v in struct.iter_unpack(fmt, raw)]
        keep = count <= MAX_KEPT_ARRAY
        kept = []
        for _ in range(count):
            v = _value(f, item)
            if keep:
                kept.append(v)
        return kept if keep else ArrayInfo(count)
    raise GGUFError(f"unknown GGUF value type {kind}")


@dataclass(frozen=True)
class ArrayInfo:
    """Stands in for a long array, such as the vocabulary, whose contents are not needed."""

    length: int


def read_header(f: Any, file_size: int) -> Header:
    if _exact(f, 4) != MAGIC:
        raise GGUFError("not a GGUF file")
    version = _scalar(f, "<I")
    if version not in (2, 3):
        raise GGUFError(f"unsupported GGUF version {version}")
    n_tensors, n_kv = _scalar(f, "<Q"), _scalar(f, "<Q")
    meta: dict[str, Any] = {}
    for _ in range(n_kv):
        key = _string(f)
        meta[key] = _value(f, _scalar(f, "<I"))
    offsets = []
    params = 0
    for _ in range(n_tensors):
        name = _string(f)
        count = 1
        for _ in range(_scalar(f, "<I")):
            count *= _scalar(f, "<Q")
        params += count
        _scalar(f, "<I")
        offsets.append((_scalar(f, "<Q"), name))
    align = int(meta.get("general.alignment", 32))
    data_start = (f.tell() + align - 1) // align * align
    offsets.sort()
    ends = [o for o, _ in offsets[1:]] + [file_size - data_start]
    tensors = {}
    for (start, name), end in zip(offsets, ends, strict=True):
        if end < start:
            raise GGUFError("tensor table does not match the file size; is the download complete?")
        tensors[name] = end - start
    return Header(meta, tensors, params)


@dataclass
class ModelInfo:
    """What the planner needs to know about one weight file."""

    name: str
    source: str
    arch: str
    n_layers: int
    file_bytes: int
    layer_dense: list[int]  # bytes per layer that are read for every token
    layer_expert: list[int]  # bytes per layer of routed experts
    embedding: int  # token embeddings: stay in RAM, only a row is read per token
    output: int  # output layer and final norm
    expert_count: int
    expert_used: int
    kv_values_per_token: int  # K and V values stored for each context token
    vocab: int
    embed_dim: int
    context_max: int
    max_expert_tensor: int
    max_dense_tensor: int = 0  # largest tensor of a layer that is not an expert
    ff_values: int = 0  # widest feed-forward activation per token, over all used experts
    recurrent: bool = False  # some layers keep a recurrent state instead of a KV cache
    params: int = 0
    tier: int = 0  # catalog ordering between models; higher is preferred

    @property
    def is_moe(self) -> bool:
        return sum(self.layer_expert) > 0

    @property
    def weight_bytes(self) -> int:
        return sum(self.layer_dense) + sum(self.layer_expert) + self.embedding + self.output

    @property
    def bits_per_weight(self) -> float:
        return self.weight_bytes * 8 / self.params if self.params else 0.0

    @property
    def quality_rank(self) -> float:
        """Orders files when no measurement exists: model tier first, then bits per weight."""
        return self.tier * 100 + self.bits_per_weight

    @property
    def expert_fraction(self) -> float:
        return self.expert_used / self.expert_count if self.expert_count else 1.0


def _per_layer(value: Any, n: int, default: int) -> list[int]:
    if isinstance(value, list):
        return [int(v) for v in value[:n]] + [default] * (n - len(value))
    return [int(value if value is not None else default)] * n


def summarize(headers: list[Header], file_bytes: int, name: str, source: str) -> ModelInfo:
    meta = headers[0].meta
    tensors: dict[str, int] = {}
    for h in headers:
        tensors.update(h.tensors)
    arch = meta.get("general.architecture")
    if not arch or f"{arch}.block_count" not in meta:
        raise GGUFError("this GGUF does not describe a language model")

    def get(key: str, default: Any = None) -> Any:
        return meta.get(f"{arch}.{key}", default)

    n = int(get("block_count"))
    dense, expert = [0] * n, [0] * n
    embedding = output = max_expert = max_dense = 0
    attention = [False] * n
    for tname, size in tensors.items():
        m = _LAYER.match(tname)
        if m and int(m[1]) < n:
            i, rest = int(m[1]), m[2]
            if "_exps" in rest:
                expert[i] += size
                max_expert = max(max_expert, size)
            else:
                dense[i] += size
                max_dense = max(max_dense, size)
            if rest.startswith(("attn_k.", "attn_qkv.", "attn_k_b.")):
                attention[i] = True
        elif tname.startswith(("token_embd.", "per_layer_token_embd.")):
            embedding += size
        else:
            output += size
    if "output.weight" not in tensors:
        # Tied embeddings: llama.cpp keeps a second copy on the GPU as the output layer.
        output += tensors.get("token_embd.weight", 0)

    embed = int(get("embedding_length", 0))
    heads = _per_layer(get("attention.head_count"), n, 1)
    heads_kv = _per_layer(get("attention.head_count_kv"), n, 0)
    if get("attention.head_count_kv") is None:
        heads_kv = heads
    kv = 0
    for i in range(n):
        if attention[i] and heads[i]:
            k = int(get("attention.key_length", embed // heads[i]))
            v = int(get("attention.value_length", embed // heads[i]))
            kv += heads_kv[i] * (k + v)

    used = int(get("expert_used_count", 0) or 0)
    ff = max(_per_layer(get("feed_forward_length"), n, 0), default=0)
    if any(expert):
        ff = max(ff, used * int(get("expert_feed_forward_length", 0) or ff))

    tokens = meta.get("tokenizer.ggml.tokens")
    vocab = tokens.length if isinstance(tokens, ArrayInfo) else len(tokens or [])
    return ModelInfo(
        name=name,
        source=source,
        arch=arch,
        n_layers=n,
        file_bytes=file_bytes,
        layer_dense=dense,
        layer_expert=expert,
        embedding=embedding,
        output=output,
        expert_count=int(get("expert_count", 0) or 0),
        expert_used=used,
        kv_values_per_token=kv,
        vocab=vocab or int(get("vocab_size", 0) or 0),
        embed_dim=embed,
        context_max=int(get("context_length", 0) or 0),
        max_expert_tensor=max_expert,
        max_dense_tensor=max_dense,
        ff_values=ff,
        recurrent=not all(attention),
        params=sum(h.params for h in headers),
    )


def split_names(first: str) -> list[str]:
    m = _SPLIT.match(first)
    if not m:
        return [first]
    total = int(m[3])
    return [f"{m[1]}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]


def load_local(path: str | Path) -> ModelInfo:
    path = Path(path)
    headers, total = [], 0
    for name in split_names(path.name):
        part = path.with_name(name)
        size = part.stat().st_size
        total += size
        f: BinaryIO
        with part.open("rb") as f:
            headers.append(read_header(f, size))
    return summarize(headers, total, path.stem, str(path))


def hf_url(repo: str, file: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(file)}"


def load_remote(repo: str, file: str) -> ModelInfo:
    headers, total = [], 0
    for name in split_names(file):
        f = HTTPFile(hf_url(repo, name))
        total += f.size
        headers.append(read_header(f, f.size))
    return summarize(headers, total, Path(file).stem, f"hf:{repo}/{file}")
