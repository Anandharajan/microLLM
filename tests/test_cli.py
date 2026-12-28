import json

import pytest
from helpers import tiny

from microllm import cli, engine, hardware, store


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROLLM_HOME", str(tmp_path / "home"))
    gpu = hardware.GPU(0, "Quadro P1000", 4096, 4000)
    machine = hardware.Machine("Test", "cpu", 6, 32000, 16000, 20.0, gpu)
    monkeypatch.setattr(hardware, "detect", lambda *a, **k: machine)


@pytest.fixture
def moe(tmp_path):
    path = tmp_path / "moe.gguf"
    tiny(path, experts=8, used=2)
    return str(path)


def test_context_parsing():
    assert cli._context("8k") == 8192 and cli._context("2048") == 2048
    for bad in ("x", "10"):
        with pytest.raises(Exception, match="context"):
            cli._context(bad)


def test_plan_json(moe, capsys):
    assert cli.main(["plan", moe, "-c", "1024", "--json"]) == 0
    best = json.loads(capsys.readouterr().out)["plans"][0]
    assert best["config"]["cpu_moe_layers"] == 0
    assert best["memory"]["vram"] < 4000 * 2**20


def test_plan_reports_when_nothing_fits(moe, capsys):
    assert cli.main(["plan", moe, "-c", "4096"]) == 1  # the test model allows 2048
    assert "Nothing fits" in capsys.readouterr().err


def test_unknown_model(capsys):
    assert cli.main(["plan", "no-such-model"]) == 1
    assert "not a catalog model" in capsys.readouterr().err


def test_bench_saves_calibration(moe, monkeypatch, capsys):
    row = {"n_prompt": 0, "n_gen": 64, "avg_ts": 50.0}
    monkeypatch.setattr(engine, "find", lambda tool: tool)
    monkeypatch.setattr(engine, "bench", lambda c, *a: [{**row, "avg_ts": 50.0 - c.cpu_moe_layers}])
    assert cli.main(["bench", moe, "-c", "1024"]) == 0
    assert len(store.load_samples()) == 3
    assert cli.main(["bench", moe, "-c", "1024"]) == 0
    assert len(store.load_samples()) == 3  # repeats replace, not pile up
    capsys.readouterr()
    cli.main(["plan", moe, "-c", "1024"])
    assert "from measurements on this computer" in capsys.readouterr().out


def test_run_backs_off_after_out_of_memory(moe, monkeypatch, capsys):
    tried = []

    class FakeServer:
        def __init__(self, config, port, free_mib):
            tried.append(config.cpu_moe_layers)

        def __enter__(self):
            if len(tried) < 3:
                raise engine.OutOfMemory("no room")
            return self

        def __exit__(self, *a):
            pass

        def chat(self, messages, max_tokens):
            yield "hello", {}
            yield "", {"predicted_per_second": 12.0}

    monkeypatch.setattr(engine, "find", lambda tool: tool)
    monkeypatch.setattr(engine, "Server", FakeServer)
    assert cli.main(["run", moe, "-c", "1024", "-p", "hi"]) == 0
    assert tried == [0, 2, 4]
    assert "12.0 tokens/s measured" in capsys.readouterr().out


def test_oom_messages():
    assert engine.looks_like_oom("ggml_cuda: failed to allocate CUDA0 buffer of size 1")
    assert not engine.looks_like_oom("error: unknown argument")


def test_gpu_buffers_ignore_host_memory_and_earlier_contexts():
    log = """load_tensors:   CPU_Mapped model buffer size =   292.36 MiB
load_tensors:        CUDA0 model buffer size =  4168.09 MiB
llama_context: constructing llama_context
llama_kv_cache:      CUDA0 KV buffer size =   100.00 MiB
sched_reserve:      CUDA0 compute buffer size =   136.01 MiB
llama_context: constructing llama_context
llama_kv_cache:      CUDA0 KV buffer size =   224.00 MiB
sched_reserve:      CUDA0 compute buffer size =   136.01 MiB
sched_reserve:  CUDA_Host compute buffer size =    15.01 MiB
"""
    assert engine.gpu_buffers_mib(log) == pytest.approx(4528.1)
    assert engine.gpu_buffers_mib("nothing here") is None


def test_model_args():
    assert engine.model_args("hf:a/b/c.gguf") == ["-hf", "a/b", "-hff", "c.gguf"]
    assert engine.model_args("/x/y.gguf") == ["-m", "/x/y.gguf"]


def test_catalog_is_consistent():
    for m in store.catalog().values():
        assert m["repo"].count("/") == 1 and m["files"] and m["tier"] > 0
        assert all(f.endswith(".gguf") and gb > 0 for f, gb in m["files"].items())


def test_a_download_needs_permission(moe, monkeypatch, capsys):
    from microllm.gguf import load_local

    m = load_local(moe)
    assert cli.may_download(m, yes=False)  # local files need none
    m.source = "hf:owner/repo/moe.gguf"
    monkeypatch.setattr(cli.sys, "stdin", type("S", (), {"isatty": lambda self: False})())
    assert not cli.may_download(m, yes=False)
    assert "GB download from owner/repo" in capsys.readouterr().out
    assert cli.may_download(m, yes=True)
    store.mark_downloaded(m.source)
    assert cli.may_download(m, yes=False)


def test_bench_does_not_calibrate_on_spilled_runs(moe, monkeypatch, capsys):
    row = {"n_prompt": 0, "n_gen": 64, "avg_ts": 5.0, "gpu_buffers_mib": 4500}
    monkeypatch.setattr(engine, "find", lambda tool: tool)
    monkeypatch.setattr(engine, "bench", lambda *a: [dict(row)])
    assert cli.main(["bench", moe, "-c", "1024"]) == 1
    assert store.load_samples() == []


def test_plan_explains_its_choice(moe, capsys):
    cli.main(["plan", moe, "-c", "1024"])
    assert "best quality that reaches 5 tokens/s" in capsys.readouterr().out


def test_calibration_is_kept_per_architecture(moe):
    from dataclasses import asdict

    from microllm.gguf import load_local
    from microllm.planner import Config, Speed

    m, prior = load_local(moe), Speed(0.02, 0.05, 0.004)
    c = Config("moe", moe, 1024, 7, 0, "f16")
    sample = {"gpu": "g", "model": asdict(m), "config": asdict(c), "tps": 20.0, "depth": 0}
    store.add_samples([sample])
    assert store.calibrated_speed(prior, "g", "llama").calibrated
    assert not store.calibrated_speed(prior, "g", "other").calibrated
    m.arch = "other"
    store.add_samples([{**sample, "model": asdict(m), "config": {**asdict(c), "model": "x"}}])
    assert store.calibrated_speed(prior, "g", "other").calibrated


def test_shipped_quality_belongs_to_the_catalog():
    table = store.quality_table()
    files = {f.removesuffix(".gguf") for f in store.catalog()["olmoe-7b"]["files"]}
    assert table["OLMoE-1B-7B-0125-Instruct-Q8_0", "f16"] == 0
    assert {f for f, _ in table} <= files


@pytest.mark.parametrize(
    "ours, text",
    [
        ([28.0, 27.5, 28.5], "27% faster"),
        ([22.0, 21.0, 23.0], "No clear difference"),
        ([22.7, 22.6, 22.8], "No clear difference"),
    ],
)
def test_demo_compares_the_same_file(moe, monkeypatch, capsys, ours, text):
    started = []

    class FakeServer:
        def __init__(self, config, port, free_mib, options):
            started.append((config.source, options))
            self.speeds = iter([0.0, *(ours if options is None else [22.0, 21.5, 22.5])])

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def generate(self, prompt, tokens):
            return {"predicted_per_second": next(self.speeds)}

    monkeypatch.setattr(engine, "find", lambda tool: tool)
    monkeypatch.setattr(engine, "Server", FakeServer)
    assert cli.main(["demo", moe, "-c", "1024"]) == 0
    assert started == [(moe, ["-c", "1024"]), (moe, None)]
    assert text in capsys.readouterr().out


def test_bench_leaves_room_for_its_own_buffers(moe, monkeypatch):
    used = []
    row = {"n_prompt": 0, "n_gen": 64, "avg_ts": 50.0}
    monkeypatch.setattr(engine, "find", lambda tool: tool)
    monkeypatch.setattr(engine, "bench", lambda c, *a: used.append(c) or [dict(row)])
    monkeypatch.setattr(cli, "bench_extra", lambda m, c: 0 if c.cpu_moe_layers >= 2 else 2**33)
    assert cli.main(["bench", moe, "-c", "1024"]) == 0
    assert min(c.cpu_moe_layers for c in used) == 2


def test_no_command_shows_where_to_start(capsys):
    assert cli.main([]) == 0
    assert "microllm run" in capsys.readouterr().out
