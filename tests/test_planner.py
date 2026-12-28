import itertools

import pytest

from microllm.gguf import ModelInfo
from microllm.planner import (
    MIB,
    Config,
    Limits,
    Speed,
    active_bytes,
    back_off,
    bench_extra,
    calibrate,
    estimate_memory,
    predict_speed,
    search,
)

PRIOR = Speed(0.02, 0.05, 0.004)


def model(name="m", moe=True, scale=1.0, layers=16, tier=0):
    dense, expert = (int(20 * MIB * scale), int(220 * MIB * scale))
    if not moe:
        dense, expert = dense + expert, 0
    return ModelInfo(
        name=name, source=f"/{name}.gguf", arch="x", n_layers=layers, file_bytes=0,
        layer_dense=[dense] * layers, layer_expert=[expert] * layers,
        embedding=60 * MIB, output=60 * MIB, expert_count=64 if moe else 0,
        expert_used=8 if moe else 0, kv_values_per_token=layers * 4096, vocab=50000,
        embed_dim=2048, context_max=8192, max_expert_tensor=expert // 3,
        max_dense_tensor=dense // 4, ff_values=8192,
        params=int(layers * (dense + expert) / scale * 2), tier=tier,
    )  # fmt: skip


def cfg(m, ngl=17, ncmoe=0, kv="f16", ctx=4096):
    return Config(m.name, m.source, ctx, ngl, ncmoe, kv)


def test_kv_memory_matches_hand_calculation():
    m = model()
    kv = estimate_memory(m, cfg(m)).kv
    assert kv == 16 * 4096 * 4096 * 2
    assert estimate_memory(m, cfg(m, kv="q8_0")).kv == int(kv / 2 * 34 / 32)


def test_moving_experts_frees_exactly_their_size():
    m = model()
    a, b = (estimate_memory(m, cfg(m, ncmoe=n)) for n in (4, 6))
    assert a.weights - b.weights == 2 * 220 * MIB
    assert b.ram - a.ram == 2 * 220 * MIB


def test_cpu_moe_moves_the_first_layers_and_ngl_keeps_the_last():
    m = model()
    m.layer_expert = [(i + 1) * MIB for i in range(16)]
    m.layer_dense = [0] * 16
    m.output = 0
    assert estimate_memory(m, cfg(m, ncmoe=15)).weights == 16 * MIB
    assert estimate_memory(m, cfg(m, ngl=2)).weights == 16 * MIB


def test_weights_are_conserved():
    for moe, ngl, n in itertools.product((True, False), range(1, 18), (0, 5, 16)):
        m = model(moe=moe)
        mem = estimate_memory(m, cfg(m, ngl, n if moe else 0))
        total_kv = m.kv_values_per_token * 4096 * 2
        assert mem.weights + mem.kv + mem.ram - 256 * MIB == m.weight_bytes + total_kv


def test_search_is_the_exhaustive_optimum_and_respects_limits():
    m = model()
    limits = Limits(vram_mib=3000, ram_mib=8000, min_speed=0)
    plans = search([m], 4096, limits, PRIOR)
    assert plans
    assert all(p.memory.vram <= (3000 - limits.margin_mib) * MIB for p in plans)
    best = max(p.tokens_per_s for p in plans if p.config.kv_type == plans[0].config.kv_type)
    assert plans[0].tokens_per_s == best


def test_quality_first_then_speed():
    big, small = model("big", scale=2, tier=0), model("small", scale=0.5)
    limits = Limits(4000, 16000, min_speed=1)
    assert search([small, big], 2048, limits, PRIOR)[0].config.model == "big"
    unreachable = Limits(4000, 16000, min_speed=1e6)
    top = search([small, big], 2048, unreachable, PRIOR)
    assert top[0].tokens_per_s == max(p.tokens_per_s for p in top)


def test_max_loss_ignores_unmeasured_and_lossy_plans():
    m = model()
    table = {("m", "f16"): 0.001, ("m", "q8_0"): 0.02}
    plans = search([m], 4096, Limits(4000, 16000, max_loss=0.01), PRIOR, table)
    assert plans and {p.config.kv_type for p in plans} == {"f16"}
    assert search([m], 4096, Limits(4000, 16000, max_loss=0.01), PRIOR, {}) == []


def test_context_beyond_the_model_limit_is_refused():
    assert search([model()], 16384, Limits(24000, 64000), PRIOR) == []


def test_no_gpu_gives_cpu_plans():
    plans = search([model()], 2048, Limits(0, 16000, min_speed=0), PRIOR)
    assert plans and all(p.config.gpu_layers == 0 for p in plans)
    assert "-ncmoe" not in plans[0].config.args()


def test_calibration_recovers_known_constants():
    truth = Speed(0.031, 0.072, 0.0065)
    a, b = model("a"), model("b", moe=False)
    points = [(a, cfg(a, ncmoe=n)) for n in (0, 6, 12, 16)] + [
        (b, cfg(b, ngl=n)) for n in (17, 8, 1)
    ]
    fitted = calibrate([(m, c, predict_speed(m, c, truth), 0) for m, c in points], PRIOR)
    for m, c in points:
        assert predict_speed(m, c, fitted) == pytest.approx(predict_speed(m, c, truth), rel=0.02)


def test_calibration_never_gives_negative_costs():
    m = model()
    noisy = [(m, cfg(m, ncmoe=n), t, 0) for n, t in ((0, 5.0), (8, 9.0), (16, 30.0))]
    s = calibrate(noisy, PRIOR)
    assert min(s.gpu_s_per_gb, s.cpu_s_per_gb, s.fixed_s) >= 0


def test_no_samples_keeps_the_prior():
    assert calibrate([], PRIOR) == PRIOR


def test_only_active_experts_are_read():
    m = model()
    gpu, cpu = active_bytes(m, cfg(m, ncmoe=16))
    assert cpu == pytest.approx(16 * 220 * MIB / 8)
    assert gpu == 16 * 20 * MIB + 60 * MIB


@pytest.mark.parametrize("moe", [True, False])
def test_back_off_always_shrinks_and_ends(moe):
    m = model(moe=moe)
    p = search([m], 2048, Limits(9000, 32000, min_speed=0), PRIOR)[0]
    for _ in range(100):
        q = back_off(m, p, PRIOR)
        if q is None:
            break
        assert q.memory.weights < p.memory.weights
        p = q
    assert q is None and p.config.gpu_layers == 0


@pytest.mark.parametrize(
    "embed, ff, ctx, measured",
    [(3584, 18944, 4096, 136.01), (1536, 8960, 4096, 65.51), (1536, 8960, 16384, 77.51)],
)
def test_compute_buffer_matches_llama_cpp(embed, ff, ctx, measured):
    """Buffer sizes logged by llama.cpp for Qwen2.5-Coder 7B and 1.5B, fully on the GPU."""
    m = model(moe=False)
    m.embed_dim, m.ff_values = embed, ff
    assert estimate_memory(m, cfg(m, ctx=ctx)).compute / MIB == pytest.approx(measured, abs=1)


@pytest.mark.parametrize(
    "layers, ctx, kv, weights, peak",
    [
        (8, 4096, "f16", 1387.52, 1695),
        (12, 4096, "f16", 1905.36, 2245),
        (12, 4096, "q8_0", 1905.36, 2235),
        (12, 16384, "f16", 1905.36, 2539),
        (12, 16384, "q4_0", 1905.36, 2265),
        (12, 32768, "f16", 1905.36, 2865),
        (12, 32768, "q4_0", 1905.36, 2387),
        (24, 4096, "f16", 3491.35, 3927),
    ],
)
def test_vram_against_a_quadro_p1000(layers, ctx, kv, weights, peak):
    """Peak MiB from nvidia-smi for Qwen2.5-Coder 7B; the estimate must be safe but close."""
    m = model(moe=False, layers=28)
    m.kv_values_per_token = 28 * 2 * 4 * 128
    m.embed_dim, m.ff_values, m.max_dense_tensor = 3584, 18944, int(36.4 * MIB)
    mem = estimate_memory(m, cfg(m, layers, ctx=ctx, kv=kv))
    estimate = weights + (mem.kv + mem.compute + mem.driver) / MIB
    print(estimate - peak)
    assert -20 < estimate - peak < 150


def test_hybrid_allowance_covers_granite():
    """Largest shortfall measured on a Quadro P1000 without the allowance was 129 MiB."""
    m = model()
    plain = estimate_memory(m, cfg(m)).vram
    m.recurrent = True
    assert estimate_memory(m, cfg(m)).vram - plain >= 129 * MIB


def test_f16_cache_in_ram_is_the_slowest():
    m = model(moe=False)
    speed = {k: predict_speed(m, cfg(m, ngl=8, kv=k), PRIOR, 4000) for k in ("f16", "q8_0")}
    full = {k: predict_speed(m, cfg(m, ngl=99, kv=k), PRIOR, 4000) for k in ("f16", "q8_0")}
    assert speed["f16"] < speed["q8_0"]
    assert full["f16"] == full["q8_0"]


@pytest.mark.parametrize(
    "vocab, embed, logged",
    [(151936, 2560, 307), (151936, 4096, 313), (100352, 1536, 205)],
)
def test_llama_bench_needs_room_for_the_whole_vocabulary(vocab, embed, logged):
    """Compute buffers in MiB that llama-bench logged for Qwen3-4B, Qwen3-8B and Granite."""
    m = model()
    m.vocab, m.embed_dim = vocab, embed
    c = cfg(m, ctx=4096)
    total = estimate_memory(m, c).compute + bench_extra(m, c)
    assert total / MIB == pytest.approx(logged, abs=5)
