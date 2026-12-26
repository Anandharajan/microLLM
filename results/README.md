# Results

One laptop: Quadro P1000 (4 GB), Core i7-8750H, 32 GB of 2400 MT/s RAM, Windows 11, mains power,
llama.cpp b13718 with CUDA 12.4. 26 December 2026. Three repeats per setting. Do not expect the
same numbers on another computer.

## The planner against llama.cpp's automatic fit

The planner chose its settings without any measurement from this machine. Both ran through
llama-server on the same real text: 3072 tokens of context, a 512-token prompt, 64 generated tokens.

| Generation speed, tokens per second | OLMoE-1B-7B Q4_K_M | Granite 4.0 H Tiny Q4_K_M |
| --- | --- | --- |
| microLLM's choice | 27.8 (26.7 to 28.7) | 23.8 (23.5 to 23.9) |
| Automatic fit, default 1024 MiB margin | 22.3 (21.5 to 23.0) | 19.5 (19.3 to 19.7) |
| Automatic fit, 128 MiB margin | 26.9 (26.6 to 27.1) | 21.9 (21.8 to 22.0) |

microLLM was 25% and 22% faster than the default. Most of that comes from using more of the GPU's
memory: once automatic fit is told to leave only 128 MiB, the lead is 3%, which is within run-to-run
variation, and 8%.

## How close is the planner to the best setting?

The sweep has 43 settings of three OLMoE files. The speed model was fitted on three of them and
predicted the rest. For each limit on quality loss, the planner's choice was compared with the
fastest setting measured, and with a planner that may only use a 16-bit KV cache.

| Loss limit | Fastest measured | Planner | Planner, f16 KV only |
| --- | --- | --- | --- |
| 0.0000 | 18.0 | 17.2 | 17.2 |
| 0.0057 | 18.1 | 17.2 | 17.2 |
| 0.0336 | 18.1 | 15.2 | 17.2 |
| 0.0721 | 32.8 | 28.9 | 17.2 |
| 0.0724 | 32.8 | 28.9 | 27.2 |
| 0.0903 | 35.2 | 33.2 | 27.2 |
| 0.1667 | 41.6 | 41.6 | 27.2 |
| 0.1669 | 42.7 | 41.6 | 40.5 |
| 0.1828 | 43.3 | 43.3 | 40.5 |

- The planner was 5% slower than the best setting at the median, and 16% slower at worst.
- **Choosing KV precision together with the rest gives a modest and uneven gain.** It ranges from
  11% slower to 22% faster than f16 only. The rows at 0.0721 and 0.1667 look better than they are:
  the f16 file misses those limits by less than the measurement error.
- The 22% is generous too. It is against f16 with 5 layers in RAM, at 27.2; f16 with 6 layers ran at
  29.7, and against that the gain is 12%.
- The f16-only column was added after the results were seen.

## Quality loss

Mean KL divergence from the Q8_0 file with an f16 KV cache, on 20 chunks of 2048 tokens of
WikiText-2. This is not the loss from the original 16-bit model, and it is not a benchmark score.

| Weights | f16 KV | q8_0 KV | q4_0 KV |
| --- | --- | --- | --- |
| Q8_0 | 0 | 0.006 | 0.034 |
| Q4_K_M | 0.072 | 0.072 | 0.090 |
| Q3_K_M | 0.167 | 0.167 | 0.183 |

An 8-bit KV cache cost almost nothing here. The weight file matters much more.

## How good are the predictions?

| Model | Median speed error | Worst | Memory estimate minus measured peak |
| --- | --- | --- | --- |
| OLMoE Q8_0 | 4% | 25% | 99 to 236 MiB, all OLMoE files |
| OLMoE Q4_K_M | 16% | 38% | |
| OLMoE Q3_K_M | 18% | 49% | |
| Granite, using OLMoE's constants | 68% | 80% | -129 to -90 MiB |

**The speed model favours a compressed KV cache too much.** On OLMoE, outside the runs used for fitting,
the median error was 3% with an f16 cache and 18% with q8_0 or q4_0, where all 28 predictions were
too fast. Later code corrects this; see below.

**One run probably overflowed unnoticed.** Q8_0 with a q4_0 cache and 8 layers in RAM peaked below
the size of llama.cpp's own buffers, unlike every other OLMoE run, so part of it was probably in
shared memory. The planner had rejected that setting.

**Granite shows two failures.** Speed constants measured on one architecture do not carry over to
another. And the formula left out Granite's recurrent state, so memory was underestimated; only the
200 MiB safety margin kept those settings from overflowing. No setting that the planner allowed
overflowed.

## Changes made after the test

The results above come from commit 6325796, unchanged. Later code:

- uses speed measurements only from the same architecture, and calls others an estimate. Fitted on
  three of Granite's own settings, the median error on its other 12 is 1%, and the worst 6%;
- adds 150 MiB for models with recurrent layers, which puts the Granite estimate 21 to 60 MiB above
  the measured peak. This number was chosen from the same data, so it has not been tested.
- charges a compressed KV cache as much reading time as an f16 one. On the same OLMoE data the median
  error for q8_0 and q4_0 falls from 18% to 4%. A [second test](../docs/kv-test.md) will check it on
  new models.

## Files

- `p1000-olmoe-2`, `p1000-granite`: the test. `report.md` lists every setting.
- `p1000-olmoe`: an earlier sweep of one file, used to correct the evaluation. Not part of the test.
  It also holds the Ollama comparison (21.0 tokens per second, against 20.6 for automatic fit then).
- `run-notes`: scripts, stage times and power samples. The laptop was on mains power throughout, no
  run failed, and none was repeated or left out. Another GPU benchmark was paused for the test; the
  GPU was empty before the first run and before each server test, but was not watched in between.

User folder names were removed from paths. The reference probabilities (2 GB) are not included.
