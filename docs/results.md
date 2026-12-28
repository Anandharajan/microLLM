# Results

One laptop: Quadro P1000 with 4 GB, Core i7-8750H, 32 GB of RAM, Windows 11, on mains power. llama.cpp
b13718, 26 and 27 December 2026. Do not expect the same numbers on another computer. The
[research branch](https://github.com/Anandharajan/microLLM/blob/research/results/README.md) has every
measurement, the test rules and the scripts.

## Models slightly too big for the card

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/speed-dark.svg">
  <img alt="Tokens per second. OLMoE: microLLM 27.8, llama.cpp tuned by hand 26.9, llama.cpp defaults 22.3. Granite: 23.8, 21.9 and 19.5" src="figures/speed-light.svg" width="860">
</picture>

- Against llama.cpp's defaults, microLLM wrote 25% and 22% faster and read prompts 14% and 18% faster.
  "Defaults" means that only the chat length and one chat at a time were set.
- Tuned by hand means one extra option, `-fitt 128`, which lets llama.cpp fill more of the card. Then
  the lead is 3%, within normal variation, and 8%.
- Among 43 measured settings of OLMoE, microLLM's choice was 5% slower than the best one at the median,
  and 16% at worst.

## Long chats

The model's memory of the chat, called the KV cache, grows with its length. Compressing it (`q8_0`)
helps once it no longer fits on the card beside the model, and not before:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/long-context-dark.svg">
  <img alt="Writing speed with an uncompressed and a q8_0 cache. Qwen3-4B: 14.2 and 12.7 tokens per second at 4,096 tokens, 2.3 and 7.1 at 16,384, 0.7 and 2.4 at 32,768. Qwen3-8B: 2.5 and 4.0 at 8,192, 1.2 and 2.6 at 16,384" src="figures/long-context-light.svg" width="860">
</picture>

This is common advice among llama.cpp users, and the compression is llama.cpp's own. microLLM
calculates when it is needed. Against llama.cpp's automatic split with the same compression, it wrote
12% faster with Qwen3-4B and 10% faster with Qwen3-8B.

### A whole job

Qwen3-4B reads a list of 31,600 tokens and answers four questions about it. One run each:

| | llama.cpp defaults | llama.cpp, tuned and compressed | microLLM |
| --- | --- | --- | --- |
| Reading the list once | 11.1 min | 11.8 min | 11.7 min |
| Writing the answers | 0.51 tokens/s | 2.23 tokens/s | 2.49 tokens/s |
| The whole job | 14.3 min | 12.4 min | 12.3 min |
| GPU memory used | 2.2 GB | 3.2 GB | 3.6 GB |
| Facts found in the list | 2 of 8 | 3 of 8 | 3 of 8 |

- Writing is almost five times faster than with the defaults. Reading is not, and takes most of the time.
- This small model got most answers wrong with every setting, also without compression.
  [Read all answers](https://github.com/Anandharajan/microLLM/blob/research/results/p1000-examples/report.md).
- The compression itself loses very little: 0.0009 nats per token, measured as KL divergence.

## Where the predictions were wrong

- **Long chats.** Predicted speeds were far too high when an uncompressed cache was partly in RAM. This
  is corrected with data from the same laptop, and not checked on another computer.
- **New model families.** Speed measurements of one family do not carry over to another. The first
  estimate for Granite was 68% too high at the median. `microllm bench` corrects it for your model.
- **Memory.** In five runs as you would use it, the estimate was between 115 MiB too high and 44 MiB too
  low. microLLM keeps 200 MiB free for this. The test program llama-bench needs up to 175 MiB more than
  estimated; `microllm bench` now leaves room for that.

There are no scores for how well the models answer. A planned test was stopped early, with too few
answers to report.
