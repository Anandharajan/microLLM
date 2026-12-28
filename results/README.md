# Results

[Test 1](#test-1-models-slightly-too-big-for-the-gpu) used mixture-of-experts models with a short context.
[Test 2](#test-2-long-contexts) used long contexts, and holds the comparison with the traditional setup.

# Test 1: models slightly too big for the GPU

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
No task scores are reported: a planned benchmark was stopped after 70 of 2,100 answers.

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

The results above come from commit 341f55f, unchanged. Later code:

- uses speed measurements only from the same architecture, and calls others an estimate. Fitted on
  three of Granite's own settings, the median error on its other 12 is 1%, and the worst 6%;
- adds 150 MiB for models with recurrent layers, which puts the Granite estimate 21 to 60 MiB above
  the measured peak. This number was chosen from the same data, so it has not been tested.
- charges a compressed KV cache as much reading time as an f16 one. On the same OLMoE data the median
  error for q8_0 and q4_0 falls from 18% to 4%. Test 2 checked this:
  it holds only while the cache is on the GPU.

# Test 2: long contexts

Same laptop and llama.cpp build, 26 and 27 December 2026. The rules were written before the runs, and
every deviation is dated: [docs/kv-test.md](../docs/kv-test.md). The generated tables are in
[p1000-kv-report](p1000-kv-report/report.md).

## Does choosing the KV cache precision help?

**Yes, at long contexts.** A q8_0 cache stays within the quality limit of 0.01 nats per token; q4_0
does not. Writing speed in tokens per second, best split for each format, median of six runs:

| Model | Context | f16 | q8_0 | q4_0 (fails the limit) | Loss q8_0 / q4_0 | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-4B Q4_K_M | 4,096 | 14.2 | 12.7 | 12.7 | 0.0009 / 0.034 | no difference: f16 is chosen |
| Qwen3-4B Q4_K_M | 16,384 | 2.3 | 7.1 | 7.4 | 0.0009 / 0.029 | helps, +201% |
| Qwen3-4B Q4_K_M | 32,768 | 0.7 | 2.4 | 4.4 | 0.0009 / 0.029 | helps, +227% |
| Qwen3-8B Q4_K_M | 8,192 | 2.5 | 4.0 | 4.6 | 0.0008 / 0.028 | helps, +59% |
| Qwen3-8B Q4_K_M | 16,384 | 1.2 | 2.6 | 3.4 | 0.0008 / 0.022 | helps, +112% |

- The loss at 32,768 tokens was measured at 16,384. Each loss rests on about 8,200 tokens of one text.
- Both models are dense, so whole layers move to RAM. This says nothing about placing experts.
- The first two rows are repeats of sweeps that ran while the laptop had a power problem. The original
  runs give the same verdicts. All of the kept runs passed the rules.
- When everything fits, compression costs speed: q8_0 wrote 11% slower at 4,096 tokens.

## The planner against automatic fit

Through llama-server at each model's longest context, three repeats:

| Tokens per second | Qwen3-4B, 32,768 | Qwen3-8B, 16,384 |
| --- | --- | --- |
| microLLM's choice (q8_0) | 2.30 | 2.50 |
| Automatic fit, 128 MiB margin, q8_0 | 2.05 | 2.28 |
| microLLM with f16 only | 0.70 | 1.15 |
| Automatic fit, 128 MiB margin, f16 | 0.60 | 1.00 |

The compression itself is llama.cpp's. The planner's own gain is the first row against the second:
12% and 10%.

## Reading is a little slower

With a nearly full context, 512 new tokens were read 2% to 9% slower by the best q8_0 setting than by
the best f16 setting, at the four points where compression helps. An answer of four tokens or more makes up for that.
This is for a text that is already in the cache; for a first reading, see the next section.

## Traditional setup against microLLM, with example answers

Qwen3-4B, 32,768 tokens of context, the same six prompts, one run each. [All answers](p1000-examples/report.md).

| | A: llama.cpp defaults | C: automatic fit, 128 MiB, q8_0 | D: microLLM's choice, q8_0 |
| --- | --- | --- | --- |
| First reading of 31,608 tokens | 667 s | 707 s | 701 s |
| Writing speed over the four answers about the list | 0.51 tokens/s | 2.23 tokens/s | 2.49 tokens/s |
| All four questions, from start to end | 856 s | 744 s | 735 s |
| Peak GPU memory | 2,299 MiB | 3,295 MiB | 3,667 MiB |
| Single lookups right | 0 of 3 | 0 of 3 | 0 of 3 |
| Five-item lookup | 2 of 5 | 3 of 5 | 3 of 5 |
| Change from 100 rupees | wrong | wrong | wrong |

- C and D gave identical answers. A differed from them in two lines.
- **The wrong answers are not caused by the compressed cache:** the uncompressed setup makes the same
  mistakes. The prompts arrived whole: the server read all 31,611 tokens without cutting, and every
  answer is in the list exactly once. Most wrong bays belong to other records, often with a similar
  number. The change question is a short prompt, and all setups gave the same wrong 64. So the mistakes
  come from this small model, its 4-bit weights or the way we asked, with thinking switched off. This
  test cannot tell which.
- Compared with A, microLLM saves time on a first reading only if the answers are longer than about 22
  tokens.
- "Defaults" means that only the context length and one slot are set. How many layers llama.cpp put on
  the GPU was not logged for A and C.
- The optional second part, with repeated runs and a q4_0 cache, was not run. So there is no measure of
  how much answers change by themselves.

## When does compression pay?

Planned in [docs/breakeven.md](../docs/breakeven.md) after the gains were known, but before the single
settings were looked at; numbers in [breakeven.json](p1000-kv-report/breakeven.json).

- From the file header and the free memory alone, the f16 cache of Qwen3-4B should stop fitting beside
  the model at 8,729 tokens. Compression did not pay at 4,096 tokens and did at 16,384 and 32,768.
  Qwen3-8B does not fit even without a cache, so its two points agree but do not test the line.
- **The forecast was far too low, because an f16 cache in RAM costs much more than its size.** Fitted
  on Qwen3-4B, a cached value in RAM took 2.7 times as long to use in f16 as in q8_0. With that, the
  speeds of Qwen3-8B, which was not used for fitting, come out with a median error of 4%, against 46%
  without it. Why llama.cpp behaves like this was not measured.

## How good were the predictions?

Poor at long contexts. With constants fitted at the shortest context, the frozen speed model was wrong
by 7% at the median at 4,096 tokens, and by 26% to 36% at the longer ones, 236% at worst. These figures
come from the frozen code, commit fb9f12c.

The choices in this test did not suffer, because they compare speeds only within a quality limit. But
the package's default mode did: it keeps the uncompressed cache as long as the predicted speed is
above 5 tokens per second. For Qwen3-4B at 16,384 tokens it predicted 8.4, where 2.3 was measured with
a nearly full context, and so kept f16. Later code charges a cache in RAM 8 times its f16 size for f16
and 3 times for q8_0 and q4_0. The factors were chosen on Qwen3-4B. The median error falls to 11% there
and to 3% on Qwen3-8B, and the default now picks q8_0 at all four long contexts. This is not tested on another
machine.

The memory estimate was too low for all 41 settings, by 20 to 175 MiB. The 200 MiB margin covered it,
and no setting overflowed.

**Cause, found on 28 December 2026:** the sweeps ran in llama-bench, which keeps the scores of the whole
vocabulary for every token of a batch. That takes about 300 MiB for Qwen3 and 200 MiB for Granite, and
the formula did not include it. llama-server, which `microllm run` uses, needs far less. In the five
server runs of these two tests' planner choices for Qwen3 and Granite, the estimate of the frozen code
was between 115 MiB above and 44 MiB below the measured use. The missing recurrent state is therefore
not needed to explain Granite's shortfall in test 1. The main branch now leaves room for this in
`microllm bench`.

# About both tests

## Files

- `p1000-olmoe-2`, `p1000-granite`: the test. `report.md` lists every setting.
- `p1000-olmoe`: an earlier sweep of one file, used to correct the evaluation. Not part of the test.
  It also holds the Ollama comparison (21.0 tokens per second, against 20.6 for automatic fit then).
- `p1000-kv`, `p1000-kv-repeat`: test 2 and its repeats. `p1000-kv-set-aside` holds five runs made in
  another power mode, not used. `p1000-kv-notes` has the run notes and clock logs.
- `p1000-kv-report`: the tables made by `kv_final.py` and `breakeven.py` from the two folders.
- `p1000-examples`: the example answers, prompts and server logs.
- `run-notes`: for test 1, the server comparison script, stage times and power samples. The laptop was on mains power throughout, no
  run failed, and none was repeated or left out. Another GPU benchmark was paused for the test; the
  GPU was empty before the first run and before each server test, but was not watched in between.

User folder names were removed from paths. The reference probabilities (2 GB) are not included. Early
trial runs and the scripts that only started and watched the runs on this laptop were removed on
27 December 2026 and are in the repository's history.

The repository's history was rewritten on 27 December 2026 to take out a draft text that did not belong
in it. No code or result changed, but commit ids did. The ids on these pages, in the notes and in the
logs are the new ones.
