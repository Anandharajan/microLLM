# Method

This describes what version 0.1.0 does. The code is `src/microllm/planner.py`.

## Choices

A setting is a tuple *(w, k, g, n, u)*:

- *w*: the weight file (model and quantisation)
- *k*: KV cache precision, `f16`, `q8_0` or `q4_0`, the same for keys and values
- *g*: `-ngl`, layers on the GPU, counted from the last layer; the output layer counts as one
- *n*: `-ncmoe`, layers whose experts stay in RAM, counted from the first layer
- *u*: micro-batch, 512, 256 or 128

The context length *C* is fixed by the user, and never reduced by the planner.

For a mixture-of-experts model the candidates are all *n* with every layer on the GPU, then all
*g* with every expert in RAM. For a dense model they are all *g*. This gives at most
3 x 3 x (2L + 2) settings per file, so the search is exhaustive over this set. Settings that split
both *g* and *n* are not tried.

## Memory

All sizes come from the GGUF header. With every part in bytes:

```
VRAM = weights on GPU + KV + compute + driver
KV on GPU = C * v * b(k) * (layers on GPU / L)
compute = u * (vocab + 8 * d) * 4 + 32 MiB + (n > 0 ? largest expert tensor : 0)
driver = 120 MiB
```

*v* is the number of KV values per token, summed over the layers that have a key projection, from
the header's head count, head size and KV head count. *b* is 2, 34/32 and 18/32 bytes for `f16`,
`q8_0` and `q4_0`. *d* is the embedding size. The compute and driver terms are approximations. A
setting is allowed when VRAM is at most the free memory minus a 200 MiB margin. RAM use is the rest
of the weights and KV plus 256 MiB, checked against free RAM minus a reserve.

Recurrent state in hybrid models is not counted. Memory-mapped weights and multimodal projectors
are not modelled.

## Speed

Time per generated token is linear in the bytes read on each side:

```
1 / speed = a * GB_gpu + b * GB_cpu + c
```

An expert tensor counts for `experts used / experts total` of its size. The KV cache counts at half
of the context length. The constants *a* and *b* start from memory bandwidth: a table of published
values for the GPU, and a measured copy speed for RAM. They are guesses until calibrated.

`microllm bench` measures up to three placements of the chosen plan with llama-bench. All stored
measurements for the GPU are then fitted by least squares on relative error, with a weak pull to the
starting values and no negative constants. This model does not cover prompt processing speed.

## Quality and the final choice

There are two modes.

- **With `--max-loss`:** quality loss is the mean KL divergence from a reference file, measured by
  `llama-perplexity` for each pair *(w, k)*. The fastest setting within the limit wins. Pairs
  without a measurement are excluded. This is the mode for the paper's experiments.
- **Default:** no quality loss is known for most files, so pairs are ranked by a fixed order: model
  tier from the catalog, then bits per weight, then KV precision. The best-ranked pair that reaches
  the minimum speed wins. If none does, the fastest setting wins.

KL divergence is only comparable between files of the same model.

If loading fails for lack of GPU memory, two layers are moved to the CPU and loading is tried again.

## Evaluation

`experiments/sweep.py` measures a full grid. `experiments/evaluate.py` fits the constants on three
placements of one file at `f16`, predicts all other settings without looking at them, and compares
the planner's choice with the best measured setting and with choosing the weights or the placement
separately. Settings that run out of memory stay in the data.
