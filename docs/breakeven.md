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

## Reading the prompt

Added on 27 December 2026 at about 04:50 UTC, after the first version of this page was committed and
still before any raw test 2 file was opened. The gains above cover writing only. A
[test on a CPU without a GPU](https://www.bigiron.cc/guides/kv-cache-quantization-q8-q4-and-turboquant-measured)
found that q8_0 and q4_0 caches make reading a prompt 2.6 to 7 times slower in llama.cpp. It
used one small model, did not find the cause, and says it may depend on the build. If it
also holds for the layers left in RAM, compression can win on writing and still lose on the whole
task. So for each point the script also reports, for the two settings compared above:

- the time to read 512 new tokens with the context almost full, which the sweep measured each time;
- the answer lengths at which the compressed setting finishes such a turn first: from the extra
  reading time divided by the time saved per written token. If it reads faster but writes slower, it
  wins only up to that length.

This is a follow-up question on a long document that has already been read. The first reading of a
whole document is reported from the example answers, for the setups that ran. Both are given whatever
they show. If reading is slower, the paper says next to every speed gain that it holds for writing.
Known beforehand: reading the list of 31,600 tokens takes about 13 minutes.

## Not new

That a compressed cache helps when it keeps layers out of RAM, and otherwise saves only space or even slows writing, is
common advice for llama.cpp users
([example](https://dev.to/woojinlim530/kv-cache-quantization-in-llamacpp-ctk-ctv-why-q4-keys-collapse-the-64k-speed-paradox--3i4j)).
What this page adds is a length calculated from the file, a check against measured speeds at
measured quality, and the cost of a cache in RAM. Published reports disagree on that cost:
the CPU test above found that q8_0 wrote faster than f16, while
[another](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7794404) measured slower writing with
q8_0 values on a server CPU, but switched on flash attention at the same time.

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
