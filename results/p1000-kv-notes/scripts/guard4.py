"""After guard3.py reports "all done", run experiments/examples.py (commit 691342e) under the same
clock rules: 3-minute check before every start, stop on two capped samples in a row, resume with the
same command. Every request to the server counts as timed. An unfinished run leaves no row, so
nothing has to be removed; anything unclear ends the guard with "needs attention".
"""
import datetime, hashlib, json, pathlib, subprocess, sys, time

import guard3 as g

OUT = g.NEW / "results" / "p1000-examples"
SCRIPT = str(g.NEW / "experiments" / "examples.py")
MODE = "ded574b5-45a0-4f42-8737-46345c09c238"


def done():
    """Finished runs: rows in the timing file and in the setups file."""
    return len(g.rows(OUT / "timing.jsonl")), len(g.rows(OUT / "setups.jsonl"))


def wait_for_main(offset):
    while True:
        new = [e["event"] for e in g.rows(g.LOGS / "guard.jsonl")[offset:]]
        if "all done" in new:
            return
        if "needs attention" in new:
            sys.exit("the main test needs attention; the examples were not started")
        time.sleep(10)


def examples(args):
    stops = {}
    while True:
        g.wait_stable(MODE)
        with open(g.LOGS / "examples.log", "ab") as f:
            p = subprocess.Popen([g.PY, *args], cwd=g.NEW, env=g.ENV, stdout=f, stderr=subprocess.STDOUT)
        g.note("start", label="examples")
        key, since, hit = done(), time.time(), None
        while p.poll() is None:
            time.sleep(5)
            recent = g.tail(g.LOGS / "state.jsonl", 6)
            if time.time() - g.stamp(recent[-1]) > 120:
                g.stop(p)
                g.attention("the state log has stopped")
            if any(r.get("mode", MODE) != MODE for r in recent):
                g.stop(p)
                g.attention("the power mode changed during a run", run=key)
            hit = g.trigger(recent, since)
            if hit:
                break
            if done() != key:
                key, since = done(), time.time()
                g.note("examples progress", timing=key[0], setups=key[1])
        if not hit:
            g.note("end", label="examples", exit=p.returncode)
            if p.returncode:
                g.attention("the examples ended with an error", exit=p.returncode)
            return
        killed = g.stop(p)
        stops[key] = stops.get(key, 0) + 1
        g.note("stop", stage="examples", run=key, reason="GPU clock below 1,000 MHz with power cap in two samples",
               samples=[datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S") for t in hit], stop_in_this_run=stops[key], killed=killed)
        if done() != key:
            g.attention("a run was recorded although the clock had dropped", run=key)
        if stops[key] >= 3:
            g.attention("three stops during the same run", run=key)


GO = g.LOGS / "examples-go.json"  # {"commit": ..., "run_options": [...]} once a newer script is in place


def wait_for_go(seconds=900):
    """Up to 15 minutes for the newer examples.py; without it the version in place runs."""
    end = time.time() + seconds
    while time.time() < end and not GO.exists():
        time.sleep(2)
    return json.loads(GO.read_text("utf-8")) if GO.exists() else {"commit": "691342e", "run_options": []}


if __name__ == "__main__":
    wait_for_main(int(sys.argv[1]))
    go = wait_for_go()
    g.note("examples queued run begins", script_sha256=hashlib.sha256(pathlib.Path(SCRIPT).read_bytes()).hexdigest(), **go)
    examples([SCRIPT, "run", str(OUT), str(g.OUT), str(g.M), g.TEXT, *go["run_options"]])
    with open(OUT / "report.md", "wb") as f:
        code = subprocess.run([g.PY, SCRIPT, "report", str(OUT)], cwd=g.NEW, env=g.ENV, stdout=f).returncode
    g.note("examples done", report_exit=code)
