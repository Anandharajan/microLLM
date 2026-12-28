"""Choose how a model shares the GPU: weight file, layer placement and KV precision.

The memory model is arithmetic on the sizes in the GGUF file plus two estimated terms (the
compute buffer and the driver's own use). The speed model is linear in the bytes each device
reads per token. Both are deliberately simple enough to check by hand; see docs/how-it-works.md.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace

from .gguf import ModelInfo

MIB = 1 << 20
KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
KV_ORDER = ["f16", "q8_0", "q4_0"]  # best quality first
DRIVER_MIB = 120  # CUDA context and allocator overhead outside llama.cpp's own buffers
RAM_RESERVE_MIB = 1024
# Cautious allowance for the recurrent state of hybrid models, which the formula leaves out.
HYBRID_MIB = 150


# Reading the cache of a layer in RAM costs far more than its bytes, most of all for f16. Measured
# on one laptop with Qwen3-4B, relative to copying the same number of f16 bytes. See
# docs/how-it-works.md.
KV_RAM_COST = {"f16": 8.0, "q8_0": 3.0, "q4_0": 3.0}


@dataclass(frozen=True)
class Speed:
    """Seconds per generated token = gpu_s*GB_gpu + cpu_s*GB_cpu + fixed."""

    gpu_s_per_gb: float
    cpu_s_per_gb: float
    fixed_s: float
    calibrated: bool = False

    @classmethod
    def from_bandwidth(cls, gpu_gbps: float, ram_gbps: float) -> Speed:
        # Real kernels reach roughly 60% of peak GPU bandwidth. A one-thread copy already
        # understates what several cores can read, so RAM is taken as measured.
        return cls(1 / (0.6 * gpu_gbps), 1 / ram_gbps, 0.004)


@dataclass(frozen=True)
class Config:
    """One runnable llama.cpp configuration."""

    model: str
    source: str
    ctx: int
    gpu_layers: int
    cpu_moe_layers: int
    kv_type: str
    ubatch: int = 512
    threads: int = 0

    def args(self) -> list[str]:
        out = [
            "-c", str(self.ctx), "-ngl", str(self.gpu_layers),
            "-ctk", self.kv_type, "-ctv", self.kv_type,
            "-ub", str(self.ubatch), "-b", str(max(self.ubatch, 512)), "-fa", "on",
        ]  # fmt: skip
        if self.cpu_moe_layers:
            out += ["-ncmoe", str(self.cpu_moe_layers)]
        if self.gpu_layers <= 0:
            out += ["-dev", "none"]  # otherwise prompt batches still use GPU memory
        if self.threads:
            out += ["-t", str(self.threads)]
        return out


@dataclass(frozen=True)
class Memory:
    weights: int
    kv: int
    compute: int
    driver: int
    ram: int

    @property
    def vram(self) -> int:
        return self.weights + self.kv + self.compute + self.driver


@dataclass(frozen=True)
class Plan:
    config: Config
    memory: Memory
    tokens_per_s: float
    quality_loss: float | None  # measured mean KL divergence, when known
    quality_rank: float  # see ModelInfo.quality_rank

    def as_dict(self) -> dict:
        d = asdict(self)
        d["memory"]["vram"] = self.memory.vram
        d["args"] = self.config.args()
        return d


def _on_gpu(m: ModelInfo, c: Config) -> list[bool]:
    # llama.cpp offloads the last layers first. One extra "layer" is the output layer.
    first = max(0, m.n_layers + 1 - c.gpu_layers)
    return [i >= first for i in range(m.n_layers)]


def estimate_memory(m: ModelInfo, c: Config) -> Memory:
    if c.gpu_layers <= 0:
        kv = int(m.kv_values_per_token * c.ctx * KV_BYTES[c.kv_type])
        return Memory(0, 0, 0, 0, m.weight_bytes + kv + 256 * MIB)
    on = _on_gpu(m, c)
    output_on_gpu = c.gpu_layers >= 1
    weights = m.output if output_on_gpu else 0
    for i in range(m.n_layers):
        if on[i]:
            weights += m.layer_dense[i]
            if i >= c.cpu_moe_layers:
                weights += m.layer_expert[i]
    kv_total = m.kv_values_per_token * c.ctx * KV_BYTES[c.kv_type]
    kv = int(kv_total * sum(on) / m.n_layers)
    # Three live feed-forward activations and residuals per token (one residual per used expert),
    # and a 16-bit attention mask. This matches llama.cpp's buffers for fully offloaded models.
    residuals = m.embed_dim * max(1, m.expert_used if m.is_moe else 1)
    compute = c.ubatch * (3 * (m.ff_values + residuals) * 4 + 2 * c.ctx)
    if not all(on):
        compute += 2 * m.max_dense_tensor  # layers in RAM are copied in for prompt batches
    if c.cpu_moe_layers and m.is_moe:
        compute += m.max_expert_tensor  # prompt batches copy CPU experts through the GPU
    if m.recurrent:
        compute += HYBRID_MIB * MIB
    ram = m.weight_bytes - weights + int(kv_total) - kv + 256 * MIB
    return Memory(weights, kv, compute, DRIVER_MIB * MIB, max(0, ram))


def bench_extra(m: ModelInfo, c: Config) -> int:
    """GPU bytes that llama-bench needs on top of estimate_memory.

    It keeps the scores of the whole vocabulary for every token of a batch, llama-server only for
    the last one. This matches the buffers logged for Qwen3 and Granite within 40 MiB.
    """
    if c.gpu_layers <= 0:
        return 0
    scores = 4 * c.ubatch * (m.vocab + 2 * m.embed_dim)
    return max(0, scores - estimate_memory(m, c).compute)


def active_bytes(m: ModelInfo, c: Config, depth: int = 0) -> tuple[float, float]:
    """Bytes read per generated token on the GPU and on the CPU, with a surcharge for KV in RAM."""
    on = _on_gpu(m, c)
    gpu = cpu = 0.0
    # A compressed cache saves space but not time: decoding it costs about what the smaller read
    # saves (docs/results.md), so every precision is charged as f16.
    kv_layer = m.kv_values_per_token * depth * KV_BYTES["f16"] / m.n_layers
    for i in range(m.n_layers):
        expert = m.layer_expert[i] * m.expert_fraction
        if on[i]:
            gpu += m.layer_dense[i] + kv_layer
            if i >= c.cpu_moe_layers:
                gpu += expert
            else:
                cpu += expert
        else:
            cpu += m.layer_dense[i] + expert + kv_layer * KV_RAM_COST[c.kv_type]
    if c.gpu_layers >= 1:
        gpu += m.output
    else:
        cpu += m.output
    return gpu, cpu


def predict_speed(m: ModelInfo, c: Config, s: Speed, depth: int = 0) -> float:
    gpu, cpu = active_bytes(m, c, depth)
    return 1 / (gpu / 1e9 * s.gpu_s_per_gb + cpu / 1e9 * s.cpu_s_per_gb + s.fixed_s)


def calibrate(samples: Iterable[tuple[ModelInfo, Config, float, int]], prior: Speed) -> Speed:
    """Fit the three speed constants to measurements of (model, config, tokens/s, depth).

    This is least squares on relative error with a weak pull towards the prior, so a few
    measurements move only the constants they actually say something about.
    """
    start = [prior.gpu_s_per_gb, prior.cpu_s_per_gb, prior.fixed_s]
    rows = []
    for m, c, tps, depth in samples:
        if tps > 0:
            gpu, cpu = active_bytes(m, c, depth)
            # Scale each constant by its prior and each row by the measured time.
            x = [gpu / 1e9 * start[0] * tps, cpu / 1e9 * start[1] * tps, start[2] * tps]
            rows.append((x, 1.0))
    if not rows:
        return prior
    pull = 1e-3 * len(rows)
    free = {0, 1, 2}
    while True:
        idx = sorted(free)
        a = [
            [sum(x[i] * x[j] for x, _ in rows) + (pull if i == j else 0.0) for j in idx]
            for i in idx
        ]
        b = [sum(x[i] * y for x, y in rows) + pull for i in idx]
        w = dict(zip(idx, _solve(a, b), strict=True))
        negative = [i for i in idx if w[i] < 0]
        if not negative:
            break
        free -= set(negative)  # a negative cost has no meaning; hold it at zero
    scale = [w.get(i, 0.0) for i in range(3)]
    return Speed(*(s * k for s, k in zip(start, scale, strict=True)), calibrated=True)


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    a = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i]))
        a[i], a[p] = a[p], a[i]
        for r in range(i + 1, n):
            f = a[r][i] / a[i][i]
            for k in range(i, n + 1):
                a[r][k] -= f * a[i][k]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (a[i][n] - sum(a[i][k] * x[k] for k in range(i + 1, n))) / a[i][i]
    return x


@dataclass(frozen=True)
class Limits:
    vram_mib: int
    ram_mib: int
    margin_mib: int = 200
    min_kv: str = "q8_0"
    min_speed: float = 5.0
    max_loss: float | None = None


def candidates(m: ModelInfo, ctx: int, limits: Limits, threads: int) -> Iterable[Config]:
    full = m.n_layers + 1
    kinds = KV_ORDER[: KV_ORDER.index(limits.min_kv) + 1]
    if m.is_moe:
        places = [(full, n) for n in range(m.n_layers + 1)]
        places += [(g, m.n_layers) for g in range(full - 1, -1, -1)]
    else:
        places = [(g, 0) for g in range(full, -1, -1)]
    for kv in kinds:
        for g, n in places:
            yield Config(m.name, m.source, ctx, g, n if g else 0, kv, threads=threads)


def search(
    models: Iterable[ModelInfo],
    ctx: int,
    limits: Limits,
    speed: Speed,
    quality: dict[tuple[str, str], float] | None = None,
    threads: int = 0,
) -> list[Plan]:
    """Return every configuration that fits, best first.

    With ``max_loss`` set, the fastest plan within that measured loss wins, and plans without a
    measurement are excluded. Otherwise the best-quality plan that reaches ``min_speed`` wins;
    if none does, the fastest wins.
    """
    quality = quality or {}
    plans = []
    for m in models:
        if m.context_max and ctx > m.context_max:
            continue
        for c in candidates(m, ctx, limits, threads):
            mem = estimate_memory(m, c)
            if c.gpu_layers and mem.vram > (limits.vram_mib - limits.margin_mib) * MIB:
                continue
            if mem.ram > (limits.ram_mib - RAM_RESERVE_MIB) * MIB:
                continue
            loss = quality.get((m.name, c.kv_type))
            if limits.max_loss is not None and (loss is None or loss > limits.max_loss):
                continue
            tps = predict_speed(m, c, speed, depth=ctx // 2)
            plans.append(Plan(c, mem, tps, loss, m.quality_rank))

    def fastest(p: Plan) -> tuple:
        return (p.tokens_per_s, -p.memory.vram)

    if limits.max_loss is not None:
        return sorted(plans, key=fastest, reverse=True)

    def best_quality(p: Plan) -> tuple:
        fast_enough = p.tokens_per_s >= limits.min_speed
        kv = -KV_ORDER.index(p.config.kv_type)
        if not fast_enough:
            return (0, p.tokens_per_s, 0, 0, 0)
        return (1, p.quality_rank, kv, p.tokens_per_s)

    return sorted(plans, key=best_quality, reverse=True)


def back_off(m: ModelInfo, p: Plan, speed: Speed) -> Plan | None:
    """The next plan to try when the engine runs out of GPU memory: move two layers off."""
    c = p.config
    if c.gpu_layers <= 0:
        return None
    if m.is_moe and c.cpu_moe_layers < m.n_layers:
        c = replace(c, cpu_moe_layers=min(m.n_layers, c.cpu_moe_layers + 2))
    else:
        c = replace(c, gpu_layers=max(0, min(c.gpu_layers, m.n_layers + 1) - 2))
        if c.gpu_layers == 0:
            c = replace(c, cpu_moe_layers=0)
    tps = predict_speed(m, c, speed, c.ctx // 2)
    return replace(p, config=c, memory=estimate_memory(m, c), tokens_per_s=tps)
