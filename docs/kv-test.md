# Test 2: when does choosing the KV cache precision matter?

Written on 26 December 2026, before any of these runs. Rules and code do not change until all
results are in. Both outcomes will be reported.

**Outcome:** choosing the KV precision helps at the longest context of both models and hurts nowhere, so
rule 5 passes for dense models. The planner is 12% and 10% faster than automatic fit with the same
compression. See the [results](../results/README.md#test-2-long-contexts).

## Why

The first test did not show that choosing KV precision together with the placement clearly helps
([results](../results/README.md)). It used two mixture-of-experts models at 3,648 tokens of context,
where the cache is small. This test uses longer contexts and models it has not seen.

## Question

At equal quality, is the fastest setting with a free choice of KV precision faster than the fastest
setting with an f16 cache?

## Setup

Same laptop and llama.cpp build as test 1: Quadro P1000 with 4 GB, b13718, CUDA 12.

| Model file | Kind | Size | Contexts |
| --- | --- | --- | --- |
| Qwen3-4B Q4_K_M | dense | 2.5 GB | 4,096, 16,384 and 32,768 |
| Qwen3-8B Q4_K_M | dense | 5.0 GB | 8,192 and 16,384 |
| Qwen3-30B-A3B Q3_K_M | mixture of experts | 14.1 GB | 8,192 and 32,768 |

For f16, q8_0 and q4_0 each, the sweep measures the fullest placement the planner allows and one
step to each side. Everything is measured in two separately shuffled rounds of three repeats, with
the context full up to the last 576 tokens.

Quality loss is the mean KL divergence from the same file with an f16 cache, on 32,768 tokens of
WikiText-2, at contexts of 4,096 to 16,384. Longer ones need more RAM than the laptop has, so
32,768 uses the loss at the longest context measured for that model.

## Rules

1. A KV precision counts as equal quality if its loss is at most 0.01 nats per token.
2. Settings that overflowed the GPU are left out. That is any setting where llama.cpp allocated more
   than was free, or where the GPU never held as much as llama.cpp allocated.
3. The joint choice **helps** if its median is at least 5% faster than the best f16 setting and the
   ranges of the six repeats do not overlap. It hurts if the same is true the other way round.
4. If no measured f16 setting fits, that is reported as a gain in reach, not in speed.
5. The claim "choosing KV precision together with placement helps at long context" stands only if it
   helps at the longest context of at least two of the three models, and hurts nowhere.

The planner's own choice, made without any speed measurement, is then timed through llama-server
against the planner with f16 only, and against automatic fit with a 128 MiB margin and an f16 or
q8_0 cache. The planner is worth using over automatic fit with q8_0 only if it is at least 5%
faster without overlap at the longest context of two models. This is a separate question from rule 5.

### Amendment, 26 December 2026, before any run

6. Rule 5 can pass on the two dense models alone. The claim holds for expert placement only if
   Qwen3-30B-A3B itself passes at 32,768 tokens. If only the dense models pass, the claim covers
   moving whole layers, and the report says that it was not shown for experts.
7. Results at 32,768 tokens assume that the quality loss is no larger there than at the longest
   context where it was measured. They are marked as such, next to the result at the longest
   context where both speed and loss were measured.

### Second amendment, 26 December 2026, before any run

8. Qwen3-30B-A3B is dropped, to keep the downloads and laptop time small. The test now covers the
   two dense models only, and rule 5 needs both of them to pass. Whatever the result, it says
   nothing about expert placement in mixture-of-experts models.

### Deviation, 26 December 2026, during the runs

Decided after part of the Qwen3-4B sweeps had been seen, and before any repeat.

Between 15:21 and 17:39 IST the laptop's battery fell from 46.5 to 5.2 Wh, although Windows
reported mains power. In the first round of the 16,384 sweep, four settings (f16 and q8_0) then ran
at a tenth to a third of their speed in the second round. The likely cause is throttling from a
charger that gave too little power; no clock speeds were logged, so this is not proven. The script
only checks for mains power and did not notice.

- Every timed stage that ran, even partly, while the battery was draining is repeated in full with
  the same commit and command, in a separate folder. The battery decides this, not the speeds, so
  it includes the 4,096 sweep, whose speeds look normal.
- A sweep is also repeated in full if the medians of any setting's two rounds differ by more than
  20%. This applies to every sweep of this test. The 20% was chosen after hearing of the slow runs.
- The main analysis uses the repeat, whatever it shows. The original is published next to it, with
  the verdict under both. If the two verdicts differ, that context is called unresolved. Runs are
  not pooled, mixed or dropped one by one.
- A stage counts as draining if the battery charge at its end is more than 2 percentage points below
  its start. There is no third run: if the repeat drains too, or its rounds differ by more than 20%,
  both are reported and the context is called unresolved.
- During the repeats, a separate logger records time, battery charge, mains state, GPU clock, power,
  temperature and throttle reason about every 30 seconds.
- The Windows power mode changed at 17:38. It stays as it is until the last repeat is done.
- Quality runs do not depend on speed and are kept.

### Second deviation, 26 December 2026, 14:20 UTC, during the runs

At 19:38 IST, in the sixth of 18 runs of the Qwen3-4B sweep at 32,768, the GPU clock fell from 1,518
to mostly 139 MHz. The driver reported a software power cap. The battery was full and not draining,
and the GPU was at 50 to 62 C. The cause is unknown; the power supply is suspected. Clocks were
normal in the first five runs. From here on the clock log decides, never the measured speed:

- **Stop.** A timed run is stopped, unrecorded, when the GPU clock is below 1,000 MHz with the power
  cap active in two log samples in a row, 30 seconds apart. This includes the sixth run.
- **Resume.** The same command continues after the clock has held 1,400 MHz or more without a power
  cap for 3 minutes under a load that is not part of the results, with the battery not falling, the
  power mode unchanged and 4,004 MiB of GPU memory free. Runs recorded before the stop are kept.
- **Recorded runs.** If the stop condition was met during a run that was already recorded, that run is
  removed and measured again, whatever its speed. The file from before the removal is published too.
- After three stops during the same run, the sweep is reported as incomplete.
- The full repeats of the 4,096 and 16,384 sweeps stay as decided, because those had no clock log.

### Addition, 26 December 2026, 14:23 UTC, before any run in the new power mode

The Windows power mode was changed at about 14:23 UTC, while the test was stopped, to deal with the
low GPU clock. Settings are only comparable within one mode, so:

- The first mode that passes the 3-minute clock check is used for everything that follows and is not
  changed again. If the new mode fails, "Best performance" while plugged in is tried next. The mode
  is recorded in the run notes.
- The Qwen3-4B sweep at 32,768 starts again from its first run in that mode. The five runs already
  recorded are set aside because of the mode, not their speed, and are published.
- The repeats of the 4,096 and 16,384 sweeps, all Qwen3-8B sweeps and all server runs use the same
  mode. The main analysis therefore rests on one mode throughout. This replaces the earlier decision
  to keep the mode set at 17:38.
- If the mode changes again during a sweep, that sweep starts again.

### Addition, 26 December 2026, 14:39 UTC, before any repeat

Windows' battery reading turned out to be unreliable: it showed 100% for over 20 minutes, then fell
from 52.2 to 40.0 Wh within 35 seconds of the charger being unplugged. It no longer decides anything
from here on. The repeats are valid or not by the GPU clock rules above and the 20% rule alone. The
battery is still logged and reported.

The runs restarted at 20:08 IST in a new power mode, after the clock had held 1,518 MHz in two
3-minute checks.

### Third amendment, 26 December 2026, 15:07 UTC, to save time

Two parts are shortened so that the test ends about three hours sooner. By then the original
Qwen3-4B sweeps at 4,096 and 16,384 and part of the one at 32,768 had been seen. No quality or
server result and no Qwen3-8B result existed.

9. Quality loss is measured on 16,384 tokens of text per setting instead of 32,768. In test 1 the
   standard error for q8_0 was 0.0002, so the 0.01 limit can still be judged.
10. The server runs are done only at the longest context of each model, where the planner is judged
    against automatic fit. There is no server comparison at the shorter contexts.

The sweeps, their two rounds, the repeats and all other rules stay the same.

### Fourth amendment, 26 December 2026, 15:09 UTC, before any quality run

11. A loss within two printed standard errors of 0.01 is borderline. The verdict is then given both
    with and without that KV precision.

llama-perplexity scores only the second half of each chunk. At a context of 16,384 the quality
result therefore rests on about 8,200 tokens of one passage, and the printed error does not show how
much the loss varies between passages.

### Addition, 27 December 2026, 01:50 UTC: a comparison with the traditional setup, with example answers

Asked for after the main results of Qwen3-4B at 32,768 tokens were known. It is not part of the
verdicts above. The script, `experiments/examples.py`, was written before any of its answers
existed. It runs after the repeats, in the same power mode and under the same GPU clock rules, on
Qwen3-4B with 32,768 tokens of context.

| | Setup |
| --- | --- |
| A | llama.cpp defaults: only `-c 32768` and one slot (`-np 1`) are set; llama.cpp picks the rest, including its 1,024 MiB margin, batch size and f16 cache |
| B | automatic fit with a 128 MiB margin, f16 cache |
| C | as B, with a q8_0 cache |
| D | the planner's joint choice, as in the main test |
| E | as B, with a q4_0 cache |
| A2 | A again, to see how much answers change when nothing changes |

- C against B is the gain of cache compression, which llama.cpp already offers. Only D against C is
  the planner's own gain.
- Speed: `serve.py` on the text of the main test, one repeat per round, two rounds, the second in
  reverse order. A2 is not timed.
- Answers: six fixed prompts. Two are short. Four ask about a made-up list of 1,500 records that
  fills about 31,600 tokens. Temperature 0, seed 1, at most 120 tokens, thinking switched off.
- Score: the share of the expected strings found in the answer. The question about the sky has no
  score. Five scored answers are far too few to measure quality, so they only illustrate it. The
  measured loss carries the claim.
- Every answer is published, including wrong ones.

### Change of order, 27 December 2026, 04:05 UTC, before any answer existed

One reading of the 31,600-token list takes about 13 minutes on this laptop, and the laptop was needed
back by about 11:00 IST. The comparison is therefore split, without any change to the prompts,
scoring or settings:

1. Setups A, C and D are asked first. This is the traditional setup against automatic fit with a
   q8_0 cache and against the planner's choice.
2. B, E, A2 and the timing rounds are an optional second step. If it is not run, the results say so.

Without the second step, the only speed of A is the one recorded while it answered. That is a single
run over few tokens, and it is compared only with the same figure for C and D. Without A2, nothing
shows how much answers change by themselves.

## Predictions

Speed gain of the best compressed setting over the best f16 setting, from the speed model with
constants from test 1. Layer sizes were approximated from the published file sizes and layouts.

| Model | Context | q8_0 | q4_0 |
| --- | --- | --- | --- |
| Qwen3-4B | 4,096 | 0% | 0% |
| Qwen3-4B | 16,384 | 46% to 49% | 46% to 49% |
| Qwen3-4B | 32,768 | 35% to 37% | 106% to 116% |
| Qwen3-8B | 8,192 | 8% to 9% | 12% to 13% |
| Qwen3-8B | 16,384 | 11% to 12% | 21% to 24% |
| Qwen3-30B-A3B | 8,192 | 1% | 2% to 3% |
| Qwen3-30B-A3B | 32,768 | 10% to 11% | 12% to 13% |

So the gain should be small for mixture-of-experts models until the f16 cache no longer fits beside
the layers, and large for dense models as soon as the cache pushes layers into RAM.

## Changes to the planner since test 1

- The speed model used to charge a compressed cache only for the bytes read, and was about 18% too
  fast for it. It now charges every precision as f16. On the test 1 data, the median error is 4%
  for q8_0 and q4_0 and 3% for f16. Test 2 is the first check on new data.
- Overflow is now also detected when the GPU never held what llama.cpp allocated. This marks one
  more run of test 1 as overflowed.

## Run it

```
python experiments/kv_test.py run results/p1000-kv MODELS_FOLDER wiki.test.raw
python experiments/kv_test.py report results/p1000-kv
python experiments/kv_final.py results/p1000-kv results/p1000-kv-repeat results/p1000-kv-final
```

The last command applies the rules above to the test and its repeats together.
