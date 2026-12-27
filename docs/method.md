# Method

This describes the current code. The first test used commit 6325796; the two later
changes are listed in [results](../results/README.md). The code is `src/microllm/planner.py`.

## Choices

A setting is a tuple *(w, k, g, n)*:

- *w*: the weight file (model and quantisation)
- *k*: KV cache precision, `f16`, `q8_0` or `q4_0`, the same for keys and values
- *g*: `-ngl`, layers on the GPU, counted from the last layer; the output layer counts as one
- *n*: `-ncmoe`, layers whose experts stay in RAM, counted from the first layer

The micro-batch *u* is always 512. Smaller values save little memory, and on the test machine 128
cut prompt speed from 377 to 226 tokens per second.

The context length *C* is fixed by the user, and never reduced by the planner.

For a mixture-of-experts model the candidates are all *n* with every layer on the GPU, then all
*g* with every expert in RAM. For a dense model they are all *g*. This gives at most
3 x (2L + 2) settings per file, so the search is exhaustive over this set. Settings that split
both *g* and *n* are not tried.

## Memory

All sizes come from the GGUF header. With every part in bytes:

```
VRAM = weights on GPU + KV + compute + driver
KV on GPU = C * v * b(k) * (layers on GPU / L)
compute = u * (12 * (f + r) + 2 * C)
        + (some layer in RAM ? 2 * largest dense tensor : 0)
        + (n > 0 ? largest expert tensor : 0)
driver = 120 MiB
```

*v* is the number of KV values per token, summed over the layers that have a key projection, from
the header's head count, head size and KV head count. *b* is 2, 34/32 and 18/32 bytes for `f16`,
`q8_0` and `q4_0`. *f* is the feed-forward width and *r* the embedding
size; for a mixture-of-experts model both are multiplied by the experts used per token. The first
compute term reproduces the buffers llama.cpp logs for two dense models that are fully on the GPU.
The terms for layers in RAM and the driver are cautious allowances. On a Quadro P1000, eight
settings of Qwen2.5-Coder 7B came out 46 to 101 MiB above the measured peak when the logged weight
size was used. The compute terms were derived from the same dense models, so this is a fit, not an
independent test. In the first independent test, 12 settings of OLMoE-1B-7B, the full estimate was 99 to 105 MiB
above the measured peak.

A setting is allowed when VRAM is at most the free memory minus a 200 MiB margin. RAM use is the
rest of the weights and KV plus 256 MiB, checked against free RAM minus a 1 GiB reserve.

Models with recurrent layers get a flat allowance of 150 MiB instead of a formula. Memory-mapped weights and multimodal projectors
are not modelled.

## Speed

Time per generated token is linear in the bytes read on each side:

```
1 / speed = a * GB_gpu + b * GB_cpu + c
```

An expert tensor counts for `experts used / experts total` of its size. The KV cache counts at half
of the context length. On the GPU it counts as f16 whatever its precision: in both tests a compressed
cache there saved space but not time. For a layer in RAM the f16 size is multiplied by 8 for f16 and
by 3 for `q8_0` and `q4_0`. These factors come from Qwen3-4B on one laptop
([results](../results/README.md#how-good-were-the-predictions)). The constants *a* and *b* start from
memory bandwidth: a table of published values for the GPU, and a measured copy speed for RAM. They are guesses until calibrated.

`microllm bench` measures up to three placements of the chosen plan with llama-bench. All stored
measurements for the GPU are then fitted by least squares on relative error, with a weak pull to the
starting values and no negative constants. Measurements of the same architecture are used alone when
there are any, because constants did not carry over from OLMoE to Granite. This model does not cover
prompt processing speed.

## Quality and the final choice

There are two modes.

- **With `--max-loss`:** quality loss is the mean KL divergence from a reference file, measured by
  `llama-perplexity` for each pair *(w, k)*. The fastest setting within the limit wins. Pairs
  without a measurement are excluded. This is the mode for the experiments.
- **Default:** no quality loss is known for most files, so pairs are ranked by a fixed order: model
  tier from the catalog, then bits per weight, then KV precision. The best-ranked pair that reaches
  the minimum speed wins. If none does, the fastest setting wins.

KL divergence is only comparable between files of the same model.

Windows drivers do not fail when GPU memory runs out. They move the excess to shared system memory,
which can be several times slower than keeping fewer layers on the GPU. microLLM therefore adds up
the GPU buffers in llama.cpp's log and treats a total above the free memory as out of memory.

If loading fails for lack of GPU memory, two layers are moved to the CPU and loading is tried again.

## Evaluation

`experiments/sweep.py` measures, for every file and KV precision, the fullest placement the planner
allows, one layer more and one less, all experts in RAM, and the midpoint. The order is shuffled
with a fixed seed. Settings that run out of memory or spill stay in the data and are marked.

`experiments/evaluate.py` fits the speed constants on three `f16` placements of the first file on
the command line: evenly spaced, starting from all experts in RAM, and never a spilled run. It
predicts all other settings blind. It then compares the planner's choice with the best measured
setting, with choosing the best weights first, and with choosing only the placement. All of them
use the same micro-batch and the same memory margin. For a second model, `--calibrate-from` takes
the constants from the first model's sweep, so nothing is fitted to the second one.

The first OLMoE Q4_K_M sweep, a grid in steps of four, was used to correct this procedure. Later
sweeps are the test.
