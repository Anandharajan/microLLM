"""Command line: setup, doctor, models, plan, run, demo and bench."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
from dataclasses import asdict, replace
from statistics import median

from . import __version__, engine, hardware, install, store
from .gguf import GGUFError, ModelInfo
from .planner import (
    KV_ORDER,
    MIB,
    Config,
    Limits,
    Plan,
    Speed,
    back_off,
    bench_extra,
    predict_speed,
    search,
)


def _context(text: str) -> int:
    t = text.lower()
    try:
        n = int(float(t[:-1]) * 1024) if t.endswith("k") else int(t)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a context length: {text}") from None
    if n < 256:
        raise argparse.ArgumentTypeError("context must be at least 256 tokens")
    return n


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="microllm", description=__doc__)
    p.add_argument("--version", action="version", version=f"microllm {__version__}")
    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("setup", help="install the tested llama.cpp build")
    s.add_argument("--force", action="store_true", help="install even if llama.cpp was found")
    s.add_argument("--cpu", action="store_true", help="install the smaller version without CUDA")

    d = sub.add_parser("doctor", help="show what microLLM detects on this machine")
    d.add_argument("--json", action="store_true")
    sub.add_parser("models", help="list the built-in models")

    def common(q: argparse.ArgumentParser) -> None:
        q.add_argument(
            "model",
            nargs="?",
            help="catalog name, GGUF path, or owner/repo/file.gguf (default: choose for me)",
        )
        q.add_argument("-c", "--context", type=_context, default=4096, help="e.g. 4096 or 8k")
        q.add_argument("--vram", type=float, metavar="GB", help="use at most this much GPU memory")
        q.add_argument("--ram", type=float, metavar="GB", help="use at most this much system RAM")
        q.add_argument("--min-speed", type=float, default=5.0, metavar="TOK/S")
        q.add_argument("--min-kv", choices=KV_ORDER, default="q8_0", help="lowest KV precision")
        q.add_argument("--max-loss", type=float, help="fastest plan within this measured loss")

    q = sub.add_parser("plan", help="show the best plan without running it")
    common(q)
    q.add_argument("--top", type=int, default=3)
    q.add_argument("--json", action="store_true")

    r = sub.add_parser("run", help="plan, start the model and chat")
    common(r)
    r.add_argument("-p", "--prompt", help="answer once and exit")
    r.add_argument("-n", "--max-tokens", type=int, default=-1)
    r.add_argument("--serve", action="store_true", help="keep an OpenAI-compatible server running")
    r.add_argument("--port", type=int, default=8080)

    r.add_argument("-y", "--yes", action="store_true", help="download without asking")

    x = sub.add_parser(
        "demo", help="time one model with llama.cpp's defaults, then with microLLM's settings"
    )
    common(x)
    x.set_defaults(model="olmoe-7b")
    x.add_argument("-y", "--yes", action="store_true", help="download without asking")
    x.add_argument("--port", type=int, default=8080)
    x.add_argument(
        "--tuned", action="store_true",
        help="also time llama.cpp's automatic fit with a 128 MiB margin",
    )  # fmt: skip

    b = sub.add_parser("bench", help="measure this machine and improve later speed predictions")
    common(b)
    b.add_argument("-y", "--yes", action="store_true", help="download without asking")
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--json", action="store_true")
    return p


def _gb(n: float) -> str:
    return f"{n / (1 << 30):.2f} GiB"


def describe_place(c: Config, m: ModelInfo) -> str:
    if not c.gpu_layers:
        return "everything on the processor"
    text = f"{min(c.gpu_layers, m.n_layers)} of {m.n_layers} layers on the GPU"
    if c.cpu_moe_layers:
        text += f", experts of {c.cpu_moe_layers} layers in RAM"
    return text


def make_plans(a: argparse.Namespace, say=print) -> tuple[list[Plan], dict, dict, object]:
    machine = hardware.detect()
    gpu = machine.gpu
    vram = gpu.free_mib if gpu else 0
    if a.vram is not None:
        if not gpu:
            say("No NVIDIA GPU was detected; planning for the --vram value you gave.")
            vram = int(a.vram * 1024)
        else:
            vram = min(int(a.vram * 1024), gpu.free_mib)
    ram = machine.ram_free_mib if a.ram is None else int(a.ram * 1024)
    limits = Limits(vram, ram, min_kv=a.min_kv, min_speed=a.min_speed, max_loss=a.max_loss)
    gpu_name = gpu.name if gpu else "none"
    prior = Speed.from_bandwidth(hardware.gpu_bandwidth_gbps(gpu_name), machine.ram_gbps)
    speeds: dict[str, Speed] = {}  # by architecture

    catalog = store.catalog()
    names = [a.model] if a.model else sorted(catalog, key=lambda n: -catalog[n]["tier"])
    max_gb = (vram + ram) * MIB / 1e9
    models: dict[tuple[str, str], ModelInfo] = {}
    plans: list[Plan] = []
    for name in names:
        found = store.resolve(name, max_gb)
        models.update({(m.name, m.source): m for m in found})
        for m in found:
            if m.arch not in speeds:
                speeds[m.arch] = store.calibrated_speed(prior, gpu_name, m.arch)
        # All files of one name share an architecture, so one search can compare them.
        speed = speeds[found[0].arch] if found else prior
        plans += search(found, a.context, limits, speed, store.quality_table(), machine.threads)
        if any(p.tokens_per_s >= a.min_speed for p in plans):
            break  # models are tried best first, so a good plan ends the search
    if not a.model:
        plans.sort(key=lambda p: (min(p.tokens_per_s, a.min_speed), p.quality_rank), reverse=True)
    return plans, models, speeds, machine


def distinct(plans: list[Plan], count: int) -> list[Plan]:
    """The best plan for each weight file and KV precision, so alternatives really differ."""
    seen, out = set(), []
    for p in plans:
        key = (p.config.model, p.config.kv_type)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out[:count]


def describe(p: Plan, m: ModelInfo, speed: Speed) -> str:
    c, mem = p.config, p.memory
    kind = "from measurements on this computer" if speed.calibrated else "an estimate"
    text = (
        f"{c.model}\n"
        f"  speed      about {p.tokens_per_s:.1f} tokens/s when answering ({kind})\n"
        f"  memory     {_gb(mem.vram)} on the GPU and {_gb(mem.ram)} of RAM\n"
        f"  chat       up to {c.ctx} tokens, roughly {round(c.ctx * 0.75, -2):.0f} English words\n"
        f"  file       {m.file_bytes / 1e9:.1f} GB"
        f"{'' if store.is_downloaded(m.source) else ' to download'}\n"
        f"  settings   {describe_place(c, m)}; {c.kv_type} KV cache;"
        f" {m.bits_per_weight:.1f} bits per weight"
    )
    if p.quality_loss is not None:
        text += f"\n  quality    measured loss {p.quality_loss:.4f} nats per token"
    return text


def why(p: Plan, a: argparse.Namespace) -> str:
    """One sentence on the rule that picked this plan, so that a surprise can be corrected."""
    if a.max_loss is not None:
        return f"Chosen as the fastest plan with a measured loss of at most {a.max_loss:g}."
    if p.tokens_per_s < a.min_speed:
        return f"No plan reaches {a.min_speed:g} tokens/s, so this is the fastest one."
    return (
        f"Chosen as the best quality that reaches {a.min_speed:g} tokens/s. "
        "For a faster, smaller file, raise --min-speed."
    )


def may_download(m: ModelInfo, yes: bool) -> bool:
    """Ask before a large download. Without a terminal, only --yes allows it."""
    if yes or store.is_downloaded(m.source):
        return True
    print(
        f"{m.name} is a {m.file_bytes / 1e9:.1f} GB download from {m.source[3:].rsplit('/', 1)[0]}"
        " on Hugging Face, unless llama.cpp already has it."
    )
    if not sys.stdin.isatty():
        print("Add --yes to allow it.", file=sys.stderr)
        return False
    try:
        return input("Continue? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _no_plan(a: argparse.Namespace) -> int:
    print(
        f"Nothing fits a {a.context}-token context within these limits.\n"
        "Try a smaller --context, --min-kv q4_0, a smaller model, or closing other programs.",
        file=sys.stderr,
    )
    return 1


def cmd_setup(a: argparse.Namespace) -> int:
    if not a.force:
        try:
            print(f"llama.cpp is already there: {engine.find('llama-server')}")
            return 0
        except engine.EngineError:
            pass
    install.install(cpu=a.cpu)
    return 0


def cmd_doctor(a: argparse.Namespace) -> int:
    m = hardware.detect()
    if a.json:
        print(json.dumps(m.as_dict(), indent=2))
        return 0
    if m.gpu:
        print(f"GPU      {m.gpu.name}, {m.gpu.free_mib} of {m.gpu.total_mib} MiB free")
    else:
        print("GPU      no NVIDIA GPU found; plans will use the CPU")
    print(f"RAM      {m.ram_free_mib} of {m.ram_total_mib} MiB free, copy speed {m.ram_gbps} GB/s")
    print(f"CPU      {m.cpu}, {m.threads} cores")
    if m.on_battery:
        print("Power    on battery; speeds will be lower and less steady than on mains power")
    name = m.gpu.name if m.gpu else "none"
    n = sum(s["gpu"] == name for s in store.load_samples())
    hint = "" if n else "; run 'microllm bench' to calibrate"
    print(f"Speed    {n} stored measurements{hint}")
    try:
        print(f"Engine   {engine.find('llama-server')}")
    except engine.EngineError as e:
        print(f"\n{e}")
        return 1
    return 0


def cmd_models(_: argparse.Namespace) -> int:
    for name, m in store.catalog().items():
        sizes = m["files"].values()
        print(f"{name:14} {m['about']} ({m['licence']}), {min(sizes)} to {max(sizes)} GB")
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    say = (lambda s: print(s, file=sys.stderr)) if a.json else print
    plans, models, speeds, machine = make_plans(a, say)
    top = distinct(plans, a.top)
    if a.json:
        out = {"machine": machine.as_dict(), "speed": {k: asdict(v) for k, v in speeds.items()},
               "plans": [p.as_dict() for p in top]}  # fmt: skip
        print(json.dumps(out, indent=2))
        return 0 if top else 1
    if not top:
        return _no_plan(a)
    for i, p in enumerate(top):
        m = models[p.config.model, p.config.source]
        print("Best plan" if i == 0 else f"\nAlternative {i}")
        print(describe(p, m, speeds[m.arch]))
    print("\n" + why(top[0], a))
    c = top[0].config
    print("\nllama-server " + " ".join(engine.model_args(c.source) + c.args()))
    return 0


def _ask(server: engine.Server, messages: list[dict], max_tokens: int) -> str:
    text, timings = "", {}
    for part, t in server.chat(messages, max_tokens):
        print(part, end="", flush=True)
        text += part
        timings = t or timings
    line = ""
    if timings.get("predicted_per_second"):
        line = f"{timings['predicted_per_second']:.1f} tokens/s measured"
        if timings.get("prompt_per_second"):
            line += f", prompt {timings['prompt_per_second']:.0f} tokens/s"
    gpu = hardware.detect(measure_ram=False).gpu
    if gpu:
        line += f", {gpu.total_mib - gpu.free_mib} of {gpu.total_mib} MiB GPU memory in use"
    print(f"\n\n[{line}]")
    return text


def cmd_run(a: argparse.Namespace) -> int:
    engine.find("llama-server")
    plans, models, speeds, machine = make_plans(a)
    if not plans:
        return _no_plan(a)
    plan: Plan | None = plans[0]
    m = models[plan.config.model, plan.config.source]
    speed = speeds[m.arch]
    free = machine.gpu.free_mib if machine.gpu else None
    print(describe(plan, m, speed))
    print(why(plan, a))
    if not may_download(m, a.yes):
        return 1
    while plan:
        print("Starting llama.cpp.\n", flush=True)
        try:
            with engine.Server(plan.config, port=a.port, free_mib=free) as server:
                store.mark_downloaded(m.source)
                _session(server, a)
            return 0
        except engine.OutOfMemory:
            plan = back_off(m, plan, speed)
            if plan:
                print("That did not fit in GPU memory. Moving two layers off and trying again.")
    print("The model did not fit even without the GPU.", file=sys.stderr)
    return 1


def _session(server: engine.Server, a: argparse.Namespace) -> None:
    if a.prompt:
        _ask(server, [{"role": "user", "content": a.prompt}], a.max_tokens)
        return
    if a.serve:
        print(f"Serving at {server.url}/v1  (Ctrl+C to stop)")
        assert server.proc
        server.proc.wait()
        return
    print("Type a message, or /exit to stop.")
    history: list[dict] = []
    while True:
        try:
            line = input("\n> ").strip()
        except EOFError:
            return
        if line in ("/exit", "/quit"):
            return
        if line:
            history.append({"role": "user", "content": line})
            history.append({"role": "assistant", "content": _ask(server, history, a.max_tokens)})


DEMO_PROMPT = "Explain step by step how a refrigerator keeps food cold.\n"
DEMO_TOKENS = 128


def _demo_run(plan: Plan, port: int, free: int | None, options: list[str] | None) -> list[float]:
    # Spilling is part of the comparison for llama.cpp's own settings, but an error in a plan.
    limit = free if options is None else None
    with engine.Server(plan.config, port=port, free_mib=limit, options=options) as server:
        server.generate(DEMO_PROMPT, 16)  # warm up, so that loading does not count
        runs = [server.generate(DEMO_PROMPT, DEMO_TOKENS) for _ in range(3)]
    return [r["predicted_per_second"] for r in runs]


def cmd_demo(a: argparse.Namespace) -> int:
    engine.find("llama-server")
    plans, models, speeds, machine = make_plans(a)
    if not plans:
        return _no_plan(a)
    plan: Plan | None = plans[0]
    m = models[plan.config.model, plan.config.source]
    free = machine.gpu.free_mib if machine.gpu else None
    if not may_download(m, a.yes):
        return 1
    print(f"Model: {m.name}, {a.context} tokens of context. The file is the same in every run.")
    if machine.on_battery:
        print("This computer is on battery, so speeds will be lower and less steady.")
    ctx = ["-c", str(a.context)]
    cases = [("llama.cpp defaults", ctx)]
    if a.tuned:
        cases.append(("llama.cpp, 128 MiB margin", [*ctx, "-fitt", "128"]))
    results = []
    for label, options in cases:
        print(f"Running {label} ...", flush=True)
        try:
            results.append((label, _demo_run(plan, a.port, free, options)))
        except engine.OutOfMemory:
            print("  It ran out of GPU memory and did not start.")
            continue
        store.mark_downloaded(m.source)
    print("Running microLLM's settings ...", flush=True)
    while plan:
        try:
            results.append(("microLLM", _demo_run(plan, a.port, free, None)))
            break
        except engine.OutOfMemory:
            plan = back_off(m, plan, speeds[m.arch])
    if not plan:
        print("The model did not fit even without the GPU.", file=sys.stderr)
        return 1
    print(f"\nTokens per second, middle of 3 runs of {DEMO_TOKENS} tokens:\n")
    top = max(median(r) for _, r in results)
    for label, runs in results:
        bar = "#" * max(1, round(30 * median(runs) / top))
        print(f"  {label:26} {median(runs):7.1f}  {bar}  ({min(runs):.1f} to {max(runs):.1f})")
    if results[0][0] != cases[0][0]:
        return 0  # the defaults did not run, so there is nothing to compare with
    before, after = results[0][1], results[-1][1]
    gain = median(after) / median(before) - 1
    overlap = min(after) <= max(before) and min(before) <= max(after)
    if overlap or abs(gain) < 0.05:
        print("\nNo clear difference. That is normal when the model fits in GPU memory anyway,")
        print("or when it runs on the CPU.")
    else:
        word = "faster" if gain > 0 else "slower"
        print(f"\nmicroLLM's settings were {abs(gain):.0%} {word} than the defaults here.")
    return 0


def neighbours(c: Config, m: ModelInfo) -> list[Config]:
    """The chosen plan plus two placements with more work on the CPU, all sure to fit."""
    if not c.gpu_layers:
        return [c]
    if m.is_moe:
        room = m.n_layers - c.cpu_moe_layers
        steps = {c.cpu_moe_layers + round(room * f) for f in (0, 0.5, 1)}
        return [replace(c, cpu_moe_layers=n) for n in sorted(steps)]
    layers = min(c.gpu_layers, m.n_layers + 1)
    return [replace(c, gpu_layers=n) for n in sorted({layers, layers // 2, 0}, reverse=True)]


def cmd_bench(a: argparse.Namespace) -> int:
    say = (lambda s: print(s, file=sys.stderr)) if a.json else print
    engine.find("llama-bench")
    plans, models, speeds, machine = make_plans(a, say)
    if not plans:
        return _no_plan(a)
    m = models[plans[0].config.model, plans[0].config.source]
    speed = speeds[m.arch]
    if not may_download(m, a.yes):
        return 1
    gpu = machine.gpu.name if machine.gpu else "none"
    start = plans[0]
    if machine.gpu:
        room = machine.gpu.free_mib if a.vram is None else min(machine.gpu.free_mib, a.vram * 1024)
        while start.config.gpu_layers and (
            start.memory.vram + bench_extra(m, start.config) > (room - Limits.margin_mib) * MIB
        ):
            start = back_off(m, start, speed) or start
    samples, report = [], []
    for c in neighbours(start.config, m):
        predicted = predict_speed(m, c, speed)
        row = {"config": asdict(c), "predicted_tps": predicted, "raw": []}
        try:
            row["raw"] = engine.bench(c, 0, min(512, c.ctx // 2), 64, a.repeats)
        except engine.OutOfMemory:
            row["error"] = "out of memory"
        gen = [r for r in row["raw"] if r["n_gen"] and not r["n_prompt"]]
        used = gen[0].get("gpu_buffers_mib") if gen else None
        if used and machine.gpu and used > machine.gpu.free_mib:
            row["error"], gen = "did not fit in GPU memory", []  # too slow to calibrate on
        if gen:
            row["measured_tps"] = gen[0]["avg_ts"]
            samples.append({"gpu": gpu, "model": asdict(m), "config": asdict(c),
                            "tps": gen[0]["avg_ts"], "depth": 0})  # fmt: skip
        report.append(row)
        got = f"{row['measured_tps']:.1f}" if gen else row.get("error", "no result")
        say(f"GPU layers {c.gpu_layers}, CPU expert layers {c.cpu_moe_layers}: "
            f"predicted {predicted:.1f}, measured {got} tokens/s")  # fmt: skip
    if samples:
        store.mark_downloaded(m.source)
        store.add_samples(samples)
        say("Saved. Later plans on this GPU will use these measurements.")
    if a.json:
        print(json.dumps({"machine": machine.as_dict(), "runs": report}, indent=2))
    return 0 if samples else 1


START = """microLLM runs AI models that are a bit too big for your graphics card.

  microllm run      pick a model for this computer, download it and chat
  microllm demo     compare llama.cpp's default settings with microLLM's
  microllm doctor   check that your graphics card and llama.cpp are found

All commands: microllm --help"""


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # Windows consoles may lack some characters
    a = _parser().parse_args(argv)
    if not a.command:
        print(START)
        return 0
    commands = {"setup": cmd_setup, "doctor": cmd_doctor, "models": cmd_models, "plan": cmd_plan,
                "run": cmd_run, "demo": cmd_demo, "bench": cmd_bench}  # fmt: skip
    try:
        return commands[a.command](a)
    except KeyboardInterrupt:
        return 130
    except urllib.error.URLError as e:
        print(f"Could not reach the server: {e}", file=sys.stderr)
    except (engine.EngineError, GGUFError, FileNotFoundError) as e:
        print(e, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
