"""Run the rest of test 2 under the stop and resume rules in docs/kv-test.md (deviations of 26 December).

Needs log_state.py running. Starts only after a 3-minute clock check passes. Stops a timed run when
two log samples in a row show the GPU below 1,000 MHz with the power cap active, then resumes after a
new check. Anything the rules leave open ends the guard with a "needs attention" event.
Then the report and the repeats. Second version: the battery is only logged and decides nothing.
Third version: switches to the shortened test (commit fb9f12c, in microLLM-kv2) as soon as the
Qwen3-4B sweep at 32,768 is recorded as finished. Given the process id of the first guard, it waits
until that one stops a run or the switch point is reached, ends it, and carries on. Stops only processes that it started.
"""
import datetime, json, os, pathlib, shutil, statistics, subprocess, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from load_check2 import check
from log_state import sample

ROOT = pathlib.Path(r"C:\microllm-bench")
REPO, M, LOGS = ROOT / "microLLM-kv", ROOT / "models", ROOT / "results" / "run-kv"
PY = str(ROOT / "venv-kv" / "Scripts" / "python.exe")
TEXT = str(ROOT / "wikitext" / "wikitext-2-raw" / "wiki.test.raw")
ENV = {**os.environ, "MICROLLM_LLAMA_DIR": str(ROOT / "llama-b13718"), "PYTHONUTF8": "1"}
NEW = ROOT / "microLLM-kv2"
OUT, AGAIN = REPO / "results" / "p1000-kv", REPO / "results" / "p1000-kv-repeat"
DRAIN = [datetime.datetime.fromisoformat(f"2026-12-26T{t}+05:30").timestamp() for t in ("15:21:11", "17:39:18")]


def rows(path):
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()] if path.exists() else []


def tail(path, n):
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - 8192))
        return [json.loads(x) for x in f.read().split(b"\n")[1:] if x.strip()][-n:]


def note(event, **k):
    row = json.dumps({"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "event": event, **k})
    with open(LOGS / "guard.jsonl", "a", encoding="utf-8") as f:
        f.write(row + "\n")
    print(row, flush=True)


def attention(why, **k):
    note("needs attention", why=why, **k)
    sys.exit(1)


def stamp(row):
    return datetime.datetime.fromisoformat(row["time"]).timestamp()


def capped(row):
    g = row.get("gpu", {})
    try:
        return int(g["memory.used"]) > 500 and int(g["clocks.sm"]) < 1000 and bool(int(g["clocks_event_reasons.active"], 16) & 4)
    except (KeyError, ValueError):
        return False


def trigger(log, since):
    """Times of the first two capped samples in a row, both after `since`."""
    log = [r for r in log if stamp(r) >= since]
    for a, b in zip(log, log[1:]):
        if capped(a) and capped(b) and stamp(b) - stamp(a) < 45:
            return stamp(a), stamp(b)
    return None


def tree(root):
    """(pid, command line) of root and everything below it, parents first."""
    r = subprocess.run(["powershell", "-NoProfile", "-c", "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    all_, found, todo = json.loads(r.stdout), [], [root]
    while todo:
        pid = todo.pop(0)
        found += [(p["ProcessId"], p["CommandLine"] or "") for p in all_ if p["ProcessId"] == pid]
        todo += [p["ProcessId"] for p in all_ if p["ParentProcessId"] == pid and p["ProcessId"] != pid]
    return found


def stop(p):
    mine = tree(p.pid)
    for pid, cmd in mine:  # parents first: kv_test.py, then sweep.py or serve.py, then llama.cpp
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
    p.wait(60)
    return [cmd[:160] for _, cmd in mine]


def wait_stable(mode):
    fails = 0
    while True:
        now = sample()
        if now["mode"] != mode:
            attention("the power mode changed", mode=now["mode"], expected=mode)
        ok, seen, free = check(mode)
        clocks = [s[1] for s in seen]
        note("clock check", ok=ok, low=min(clocks), high=max(clocks), bad=sum(not s[-1] for s in seen), of=len(seen), free=free)
        if ok:
            return
        fails += 1
        if fails == 3:
            attention("the clock check failed three times in a row")
        time.sleep(300)


def stage_now(log):
    """(name, kind) of the stage announced last in this log."""
    names = [x[3:].strip() for x in log.read_text("utf-8", "replace").splitlines() if x.startswith("== ")]
    return names[-1] if names else ""


def recorded_during(path, times):
    """Indexes of recorded sweep rows whose run held both trigger samples."""
    r = rows(path)
    ends = [x["time"] for x in r[1:]] + [path.stat().st_mtime]  # a row is written when its run ends
    return [i for i, x in enumerate(r) if x["time"] <= times[0] and times[1] <= ends[i]]


def remove(path, index):
    n = 1
    while (copy := path.with_name(f"{path.stem}-before-remeasure-{n}.jsonl")).exists():
        n += 1
    shutil.copy2(path, copy)
    lines = path.read_text("utf-8").splitlines(keepends=True)
    path.write_text("".join(x for i, x in enumerate(lines) if i != index), "utf-8", newline="\n")
    note("row removed for remeasuring", file=str(path.relative_to(REPO)), row=index, copy=copy.name)


def earlier_stops():
    """Stops per run that are already in the event log, so that a takeover keeps the count."""
    stops, last = {}, None
    for e in rows(LOGS / "guard.jsonl"):
        if e["event"] == "stop":
            last = (e["stage"], e["rows"] or 0)
            stops[last] = e["stop_in_this_run"]
        elif e["event"] == "row removed for remeasuring" and last:
            new = (last[0], e["row"])
            stops[new] = stops.pop(last)
            last = None
    return stops


SWITCH = "Qwen_Qwen3-4B-Q4_K_M sweep 32768"
PARTIAL = OUT / "Qwen_Qwen3-4B-Q4_K_M" / "kld-4096"


def switch_due():
    return any(x["stage"] == SWITCH and x["exit"] == 0 for x in rows(OUT / "stages.jsonl"))


def clear_partial():
    """After the switch: delete the quality folder the long version had just begun."""
    if any(" quality " in x["stage"] for x in rows(OUT / "stages.jsonl")):
        attention("a full-length quality run had already finished; it is kept")
    if (PARTIAL / "quality.jsonl").exists():
        attention("the quality folder already holds results; it is kept")
    if PARTIAL.exists():
        files = {f.name: f.stat().st_size for f in PARTIAL.iterdir()}
        shutil.rmtree(PARTIAL)
        note("partial quality folder deleted", files=files)
    note("switched to the shortened test", commit="fb9f12c")


def take_over(pid):
    start = len(rows(LOGS / "guard.jsonl"))
    print("waiting to take over from", pid, flush=True)
    while True:
        time.sleep(1)
        new = [e["event"] for e in rows(LOGS / "guard.jsonl")[start:]]
        if "needs attention" in new or "end" in new:
            sys.exit(f"the first guard ended: {new}")
        if "stop" in new or switch_due():
            break
    if "stop" in new:
        time.sleep(5)  # it may still remove a recorded row
        if "needs attention" in [e["event"] for e in rows(LOGS / "guard.jsonl")[start:]]:
            sys.exit("the first guard needs attention")
    mine = tree(pid)
    if not mine or "guard.py" not in mine[0][1]:
        attention("the first guard is not running as expected")
    if any("sweep.py" in c or "serve.py" in c for _, c in mine):
        attention("a timed run was active at the takeover")
    for p, _ in mine:  # parents first: guard, kv_test.py, quality.py, llama-perplexity
        subprocess.run(["taskkill", "/F", "/PID", str(p)], capture_output=True)
    note("third guard took over", ended=[c[:120] for _, c in mine])
    time.sleep(3)
    if switch_due():
        clear_partial()


def guarded(args, log, sweep_file, label, mode, cwd=REPO, until=None):
    """Run a command until it ends by itself or until() is true, with stops and resumes. sweep_file(stage) gives its results."""
    stops = earlier_stops()
    while True:
        wait_stable(mode)
        start = time.time()
        with open(log, "ab") as f:
            p = subprocess.Popen([PY, *args], cwd=cwd, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        note("start", label=label, script=args[0])
        stage, since, hit = None, start, None
        while p.poll() is None:
            time.sleep(1 if until else 5)
            if until and until():
                note("switch point", ended=stop(p))
                time.sleep(3)
                return
            name = label if " repeat " in label else stage_now(log)
            if name != stage:
                stage, since = name, time.time()
                note("stage", name=stage)
            if " quality " in stage:
                since = time.time()
                continue
            recent = tail(LOGS / "state.jsonl", 6)
            if time.time() - stamp(recent[-1]) > 120:
                stop(p)
                attention("the state log has stopped")
            if any(r.get("mode", mode) != mode for r in recent):
                stop(p)
                attention("the power mode changed during a run", stage=stage)
            hit = trigger(recent, since)
            if hit:
                break
        if not hit:
            note("end", label=label, exit=p.returncode)
            if p.returncode:
                attention("the test ended with an error", label=label, exit=p.returncode)
            return
        killed = stop(p)
        file = sweep_file(stage)
        if file:
            found = recorded_during(file, hit) if file.exists() else []
            key = (stage, found[0] if found else len(rows(file)))
        else:
            found, key = [], (stage, 0)
        stops[key] = stops.get(key, 0) + 1
        note("stop", stage=stage, reason="GPU clock below 1,000 MHz with power cap in two samples", samples=[datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S") for t in hit], rows=len(rows(file)) if file else None, stop_in_this_run=stops[key], killed=killed)
        if not file and any(s["stage"] == stage for s in rows(OUT / "stages.jsonl")):
            attention("a server run was recorded although the clock had dropped", stage=stage)
        if found:
            if len(found) != 1:
                attention("unclear which recorded run was affected", rows=found)
            remove(file, found[0])
        if stops[key] >= 3:
            attention("three stops during the same run", stage=stage)


def main_file(stage):
    if " sweep " not in stage:
        return None
    name, ctx = stage.split(" sweep ")
    return OUT / name / f"ctx-{ctx}" / "sweep.jsonl"


def affected():
    found = []
    for s in rows(OUT / "stages.jsonl"):
        if " sweep " not in s["stage"]:
            continue
        overlap = s["start"] < DRAIN[1] and s["start"] + s["seconds"] > DRAIN[0]
        name, ctx = s["stage"].split(" sweep ")
        both = {}
        for r in rows(main_file(s["stage"])):
            gen = [x for x in r["raw"] if x["n_gen"]]
            if gen:
                both.setdefault(json.dumps(r["config"], sort_keys=True), {})[r["round"]] = statistics.median(gen[0]["samples_ts"])
        gap = max((max(v.values()) / min(v.values()) - 1 for v in both.values() if len(v) > 1), default=0)
        if overlap or gap > 0.2:
            found.append((name, int(ctx), f"drain overlap={overlap}, largest round gap={gap:.1%}"))
    return found


if __name__ == "__main__":
    mode = "ded574b5-45a0-4f42-8737-46345c09c238"  # set at 20:01:20, kept to the end
    if len(sys.argv) > 1:
        take_over(int(sys.argv[1]))
    note("guard start", mode=mode)
    if not switch_due():  # the first guard stopped a run of the sweep before the switch point
        guarded(["experiments/kv_test.py", "run", "results/p1000-kv", str(M), TEXT], LOGS / "run.log", main_file, "main", mode, until=switch_due)
        clear_partial()
    guarded([str(NEW / "experiments" / "kv_test.py"), "run", str(OUT), str(M), TEXT], LOGS / "run.log", main_file, "main", mode, cwd=NEW)
    with open(LOGS / "report.log", "ab") as f:
        code = subprocess.run([PY, str(NEW / "experiments" / "kv_test.py"), "report", str(OUT)], cwd=NEW, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
    note("report", exit=code)
    for name, ctx, why in affected():
        folder = AGAIN / name / f"ctx-{ctx}"
        if folder.exists():
            attention("a repeat folder already exists", folder=str(folder.relative_to(REPO)))
        b = sample()
        note("repeat start", model=name, ctx=ctx, why=why, battery=b["pct"])
        folder.parent.mkdir(parents=True, exist_ok=True)
        guarded(["experiments/sweep.py", str(folder.relative_to(REPO)), str(M / f"{name}.gguf"), "--placements", "limit",
                 "--rounds", "2", "--repeats", "3", "--depth", str(ctx - 576)],
                LOGS / "repeat.log", lambda _: folder / "sweep.jsonl", f"{name} repeat {ctx}", mode)
        end = sample()["pct"]
        note("repeat end", model=name, ctx=ctx, battery=end)
    note("all done")
