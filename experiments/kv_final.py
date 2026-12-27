"""Apply the rules of docs/kv-test.md to the second test and its repeats.

    python experiments/kv_final.py results/p1000-kv results/p1000-kv-repeat results/p1000-kv-final

The main analysis takes every repeated sweep from the repeat folder and the rest from the first
folder. The original verdict of each repeated context is shown next to it. This script was written
before the results of the repeats were seen; kv_test.py is unchanged.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
from pathlib import Path
from statistics import median

import kv_test


def round_gap(rows: list[dict]) -> float:
    """The largest difference between the medians of one setting's two rounds."""
    speeds: dict[str, list[float]] = {}
    for r in rows:
        gen = [x for x in r["raw"] if x["n_gen"]]
        if gen and not r["spilled"]:
            key = json.dumps(r["config"], sort_keys=True)
            speeds.setdefault(key, []).append(median(gen[0]["samples_ts"]))
    return max((max(v) / min(v) - 1 for v in speeds.values() if len(v) > 1), default=0.0)


def merge(first: Path, repeat: Path, out: Path) -> list[tuple[str, int]]:
    """Copy the first folder and swap in the sweeps that were repeated."""
    if out.exists():
        raise SystemExit(f"{out} exists already")
    shutil.copytree(first, out)
    swapped = []
    for name, contexts, _ in kv_test.CASES:
        for ctx in contexts:
            new = repeat / name / f"ctx-{ctx}"
            if new.exists():
                shutil.rmtree(out / name / f"ctx-{ctx}")
                shutil.copytree(new, out / name / f"ctx-{ctx}")
                swapped.append((name, ctx))
    return swapped


def borderline(out: Path, name: str, ctx: int) -> list[str]:
    """KV precisions whose loss is within two standard errors of the limit (rule 11)."""
    scored = {n: s for n, _, s in kv_test.CASES}[name]
    use = max((c for c in scored if c <= ctx), default=scored[0])
    losses = kv_test.read(out / name / f"kld-{use}/quality.jsonl")
    near = [q for q in losses if abs(q["kld"] - kv_test.MAX_LOSS) <= 2 * q["stderr"]]
    return [q["kv"] for q in near if q["kv"] != "f16"]


def server_verdict(server: dict, other: str) -> str:
    a, b = server.get("joint"), server.get(other)
    if not a or not b or a["error"] or b["error"]:
        return "not measured"
    gain = median(a["tps"]) / median(b["tps"]) - 1
    return f"{kv_test.verdict(a['tps'], b['tps'])} ({gain:+.0%})"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("first", type=Path)
    p.add_argument("repeat", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()

    swapped = merge(a.first, a.repeat, a.out)
    before = {(r["model"], r["ctx"]): r for r in kv_test.summary(a.first)}
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        kv_test.report(a.out)
        rows = json.loads((a.out / "summary.json").read_text("utf-8"))
        print("\n| Model | Context | Verdict | First run | Rounds differ by at most | Final |")
        print("| --- | --- | --- | --- | --- | --- |")
        final = {}
        for r in rows:
            key = (r["model"], r["ctx"])
            sweep = kv_test.read(a.out / r["model"] / f"ctx-{r['ctx']}/sweep.jsonl")
            gap = round_gap(sweep)
            old = before[key]["verdict"] if key in swapped else "not repeated"
            final[key] = r["verdict"]
            if key in swapped and (old != r["verdict"] or gap > 0.2):
                final[key] = "unresolved"
            elif gap > 0.2:
                final[key] += "; needs a repeat, rounds differ by more than 20%"
            near = borderline(a.out, *key)
            if near:
                final[key] += f"; loss of {' and '.join(near)} is borderline"
            print(f"| {r['model']} | {r['ctx']} | {r['verdict']} | {old} | {gap:.0%} "
                  f"| {final[key]} |")  # fmt: skip
        longest = [(n, c[-1]) for n, c, _ in kv_test.CASES]
        passed = all(final[k] == "helps" for k in longest) and "hurts" not in final.values()
        print(f"\nRule 5, choosing the KV precision helps at long context: {passed}")
        print("\n| Model | Context | Joint against f16 only | Joint against automatic fit, q8_0 |")
        print("| --- | --- | --- | --- |")
        wins = []
        for r in rows:
            if (r["model"], r["ctx"]) in longest:
                fit = server_verdict(r["server"], "auto-fit q8_0")
                wins.append(fit.startswith("helps"))
                print(f"| {r['model']} | {r['ctx']} | {server_verdict(r['server'], 'f16 only')} "
                      f"| {fit} |")  # fmt: skip
        print(f"\nPlanner worth using over automatic fit with q8_0: {all(wins)}")
        print("\n| Model | Context | Median speed error | Worst |\n| --- | --- | --- | --- |")
        for r in rows:
            e = r["speed_error"]
            if e:
                print(f"| {r['model']} | {r['ctx']} | {e['median']:.0%} | {e['worst']:.0%} |")
    (a.out / "report.md").write_text(text.getvalue(), "utf-8")
    print(text.getvalue())


if __name__ == "__main__":
    main()
