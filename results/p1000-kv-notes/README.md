# Run notes: longer-context test and example answers, 26 and 27 December 2026

Laptop: Lenovo ThinkPad P52, Quadro P1000 4 GB, i7-8750H (6 threads used), 32 GB RAM, Windows 11, driver 573.22. The screen runs on the Intel graphics chip. llama.cpp b13718 (CUDA). All times are IST.

## Code
- Start to 27 Dec 00:48:26: commit 33fbbdd. From 00:48:29: commit fb9f12c (shorter quality text, server runs only at the longest context). The old version was ended a few seconds into its first quality stage; the empty partial folder was deleted.
- The two repeats: sweep.py from 33fbbdd, with the options that kv_test.py uses.
- Examples: examples.py from commit 59eaa1e (SHA-256 c3dae804...), taken from the project files and added to the fb9f12c clone. Setups A, C and D only; the --rest step was not run. An earlier version (691342e) was queued and cancelled before it started.
- No code or setting was changed. The launcher, clock logger and guard only ran on this laptop. They are in the repository's history; their rules are in [docs/kv-test.md](../../docs/kv-test.md).

## Stages
Sweep rows are kept under the name of the stage. The clock logger started on 26 Dec at 18:21, so earlier stages have no or few clock samples. Low samples without a power cap are idle gaps between runs.

| Stage | Start (IST) | End (IST) | Seconds | Clock samples | Below 1,000 MHz | With power cap |
|---|---|---|---|---|---|---|
| Qwen_Qwen3-4B-Q4_K_M sweep 4096 | 26 Dec 15:21:52 | 26 Dec 15:34:16 | 744 | 0 | 0 | 0 |
| Qwen_Qwen3-4B-Q4_K_M sweep 16384 | 26 Dec 15:34:16 | 26 Dec 18:17:45 | 9809 | 0 | 0 | 0 |
| Qwen_Qwen3-4B-Q4_K_M sweep 32768 | 26 Dec 20:08:41 | 27 Dec 00:48:23 | 16782 | 558 | 3 | 0 |
| Qwen_Qwen3-4B-Q4_K_M quality 4096 | 27 Dec 00:51:57 | 27 Dec 00:58:01 | 364 | 13 | 0 | 0 |
| Qwen_Qwen3-4B-Q4_K_M quality 16384 | 27 Dec 00:58:01 | 27 Dec 01:09:58 | 717 | 23 | 0 | 0 |
| Qwen_Qwen3-4B-Q4_K_M server 32768 joint | 27 Dec 01:09:59 | 27 Dec 01:48:21 | 2302 | 77 | 1 | 0 |
| Qwen_Qwen3-4B-Q4_K_M server 32768 f16 only | 27 Dec 01:48:21 | 27 Dec 02:26:59 | 2319 | 77 | 0 | 0 |
| Qwen_Qwen3-4B-Q4_K_M server 32768 auto-fit f16 | 27 Dec 02:26:59 | 27 Dec 03:06:40 | 2381 | 79 | 1 | 0 |
| Qwen_Qwen3-4B-Q4_K_M server 32768 auto-fit q8_0 | 27 Dec 03:06:40 | 27 Dec 03:45:28 | 2328 | 78 | 0 | 0 |
| Qwen_Qwen3-8B-Q4_K_M sweep 8192 | 27 Dec 03:45:28 | 27 Dec 04:42:14 | 3406 | 113 | 6 | 0 |
| Qwen_Qwen3-8B-Q4_K_M sweep 16384 | 27 Dec 04:42:14 | 27 Dec 06:47:28 | 7514 | 250 | 2 | 0 |
| Qwen_Qwen3-8B-Q4_K_M quality 8192 | 27 Dec 06:47:28 | 27 Dec 06:58:50 | 682 | 22 | 0 | 0 |
| Qwen_Qwen3-8B-Q4_K_M quality 16384 | 27 Dec 06:58:51 | 27 Dec 07:14:13 | 923 | 31 | 1 | 0 |
| Qwen_Qwen3-8B-Q4_K_M server 16384 joint | 27 Dec 07:14:14 | 27 Dec 07:29:28 | 914 | 31 | 0 | 0 |
| Qwen_Qwen3-8B-Q4_K_M server 16384 f16 only | 27 Dec 07:29:28 | 27 Dec 07:45:31 | 963 | 32 | 0 | 0 |
| Qwen_Qwen3-8B-Q4_K_M server 16384 auto-fit f16 | 27 Dec 07:45:31 | 27 Dec 08:02:01 | 989 | 33 | 1 | 0 |
| Qwen_Qwen3-8B-Q4_K_M server 16384 auto-fit q8_0 | 27 Dec 08:02:01 | 27 Dec 08:17:28 | 928 | 30 | 0 | 0 |
| Qwen_Qwen3-4B-Q4_K_M repeat 4096 (from the guard log) | 27 Dec 08:20:59 | 27 Dec 08:33:14 | 735 | 25 | 8 | 0 |
| Qwen_Qwen3-4B-Q4_K_M repeat 16384 (from the guard log) | 27 Dec 08:36:42 | 27 Dec 09:56:29 | 4787 | 159 | 4 | 0 |
| examples (from the guard log) | 27 Dec 10:00:05 | 27 Dec 10:40:16 | 2411 | 80 | 5 | 0 |

Stops, removed runs or problems recorded by the guard since 26 Dec 20:08: 0.

### Times that were not recorded
- Planning: not timed separately. The planner runs inside kv_test.py between stages and inside examples.py.
- Model loading: not timed separately in the sweeps, quality runs or server runs. It is part of each stage's seconds. The example server logs hold llama-server's own output.
- The first, long read of the text in each server run: its timing was not kept in servers.jsonl. It is also part of the stage's seconds.
- Each sweep row has its start time, not its end time.
- The repeats are not in stages.jsonl; their times come from logs/guard.jsonl.
- GPU power draw: the driver reports it as not available.

### Example setups
- Setup A started 27 Dec 10:00:06; peak GPU memory 2299 MiB; layers on the GPU None; free before start 4004 MiB; spilled: False.
- Setup C started 27 Dec 10:14:52; peak GPU memory 3295 MiB; layers on the GPU None; free before start 4004 MiB; spilled: False.
- Setup D started 27 Dec 10:27:38; peak GPU memory 3667 MiB; layers on the GPU None; free before start 4004 MiB; spilled: False.

## The slowdown on 26 December
- About 15:58 to 17:39: the GPU was slow and the battery fell from 46.5 to 5.2 Wh, while Windows reported mains power. In the 16,384 sweep, round 1 of f16 at 26 and 27 layers and q8_0 at 35 and 36 layers ran 3 to 9 times slower than round 2.
- 17:39:08: charger disconnected; 17:39:18: reconnected. Speeds then recovered. There was no clock log yet, so the clock during this period is unknown.
- 19:38:46: slow again, now seen in the log: mostly 139 MHz with a software power cap, at 50 to 62 C. 19:52:22: test stopped by hand, with the sixth run of the 32,768 sweep unrecorded.
- 19:53 (1 minute) and 19:55 to 19:58: clock checks failed. The second had 12 of 18 samples at 139 MHz.
- 20:01:02 charger disconnected, 20:01:37 reconnected, and the power mode was changed at 20:01:20.
- 20:01 to 20:04 and 20:05 to 20:08: clock checks passed, all samples at 1,518 MHz. 20:08:41: test restarted.
- The cause is unknown; the power supply is suspected. The charger's wattage is not known.
- The battery reading is unreliable: it stayed at 100% and then fell from 52.2 to 40.0 Wh within 35 seconds of unplugging. It is logged but decided nothing after that.

## Power mode (Windows overlay ids)
- 17:38:32: 961cc777-..., 19:52:35: all zeros, 20:01:20: ded574b5-45a0-4f42-8737-46345c09c238. From memory these are "Best power efficiency", "Balanced" and "Best performance"; I did not confirm the names. The mode before 17:38 was not logged. The power plan was Balanced.
- Mode in every log sample since the restart: ded574b5-45a0-4f42-8737-46345c09c238
- Log samples with mains power off, since 18:21 on 26 Dec: 20:01:20

## Set aside and repeated
- p1000-kv-set-aside: the first five runs of the 32,768 sweep, made in the earlier power mode. Kept because of the mode, not their speed, and not used.
- p1000-kv-repeat: the 4,096 and 16,384 sweeps of Qwen3-4B, in full, one repeat each. They are the main result; the originals are in p1000-kv. No other sweep had a round gap above 20%.
- logs/report.log uses the originals. logs/report-with-repeats.md uses the repeats. All five verdicts are the same in both.

## Conditions
- Another benchmark was paused for this test. Before each start, the guard checked that 4,004 MiB of GPU memory was free.
- Light checks of the logs were made during the runs.

## Not included
- The models and any reference.kld file.
- The Windows user folder name, removed from the paths in these files.
