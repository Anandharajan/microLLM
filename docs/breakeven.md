# When does compressing the KV cache pay? Analysis plan

Written on 27 December 2026, after the main results of test 2 were known and before its raw sweep
files were opened for this analysis. **The rule below was formed after seeing results.** It explains
those results; it does not predict them. Only new runs could test it.

Known when this was written: the five gains of the best compressed setting within the quality limit
over the best f16 setting (Qwen3-4B: +0%, +201%, +227% at 4,096, 16,384 and 32,768 tokens; Qwen3-8B:
+59%, +112% at 8,192 and 16,384), the quality losses, the server speeds, the best speeds of Qwen3-4B
at 32,768, and the forecasts in `kv-test.md`, which were far too low. A rough estimate with guessed
layer counts suggested that a layer with a long f16 cache in RAM costs about five times what the
speed model says. Not looked at: the speed of any single setting other than those, layer counts, and
how speed depends on the placement.

## The rule

Compression pays once the f16 cache no longer fits on the GPU beside all layers, and not before.
The memory formula of the planner gives that context length, `c*`, from the file header and the free
memory, without any speed measurement. "Pays" means what it means in test 2: at least 5% faster at
equal quality, ranges not overlapping.

- For each of the five points, the script reports `c*`, whether the context is above it, and whether
  compression paid. All five are listed, whatever they show.
- The rule does not say how large the gain is.

## Why the forecast was too low

Three speed models, each linear in time per token:

| Model | Terms | Constants from |
| --- | --- | --- |
| M0 | the planner's three | test 1, as in the published forecast: once from OLMoE, once from Granite |
| M1 | the same three | fitted to all valid Qwen3-4B settings |
| M2 | M1, with a separate cost per cached GB in RAM for f16, q8_0 and q4_0 | the same settings |

Qwen3-8B is never used for fitting. The cache is counted in f16 bytes for every format, so the three
new constants compare the time for the same number of cached values. The fixed cost stays at the
planner's 4 ms, because one model's data cannot separate it from the cost of weights.

- Reported for each: the median absolute error of the speeds on Qwen3-8B, and the predicted gain next
  to the measured gain at both of its contexts.
- The explanation "attention over an f16 cache in RAM costs much more than its bytes" is **supported**
  if M2's median error on Qwen3-8B is below M1's, and its f16 constant is at least twice its q8_0
  constant. Otherwise it is reported as not supported, also if one of the two formats was never
  measured in RAM or its constant comes out as zero.
- M1 separates "wrong constants" from "wrong form": if M1 does as well as M2, the forecast failed only
  because test 1's constants did not carry over.

## Limits

One laptop, one engine build, two models of one family, five points. The cause inside llama.cpp is
not measured, only the cost. Both models are dense, so in both of them the cache moves to RAM with its
layer. When only experts are moved, the cache stays on the GPU, and test 1 found little gain there.

If a model is too big for the GPU even without a cache, `c*` is 0 and the rule says that compression
pays at every context. That cannot be right for very short ones, where the cache is tiny. Qwen3-8B is
probably such a model, and its shortest measured context is 8,192, so this test cannot show where the
rule fails.

## Run it

```
python experiments/breakeven.py results/p1000-kv-final
```

The folder is the output of `experiments/kv_final.py`. No raw test 2 file was in this repository, or
opened for this analysis, when this page and the script were committed.
