# Results

## Quadro P1000 laptop, OLMoE-1B-7B Q4_K_M (26 December 2026)

Partial. Two more weight files, a second model and the quality measurements are still to come.

Machine: Quadro P1000 (4 GB), Core i7-8750H, 32 GB of 2400 MT/s RAM, Windows 11, mains power,
llama.cpp b13718 with CUDA 12.4. Sweep code: commit 3ffc447. Depth 3072 tokens, prompt 512,
64 generated tokens, mean of three repeats, all layers on the GPU except the experts listed.

Generation speed in tokens per second, by number of layers whose experts are in RAM:

| KV cache | 0 | 4 | 8 | 12 | 16 |
| --- | --- | --- | --- | --- | --- |
| f16 | 6.53, spilled | 31.42 | 22.57 | 20.09 | 18.08 |
| q8_0 | 8.74, spilled | 31.61 | 25.69 | 21.67 | 15.34 |
| q4_0 | 10.05, spilled | 31.70 | 24.53 | 20.26 | 17.16 |

"Spilled" means that llama.cpp's buffers were larger than the free GPU memory, so the Windows
driver used shared system memory. The q8_0 row with 16 layers is noisy: 17.8, 15.8 and 12.4.

Other ways to run the same file, through llama-server on real text with the same depth:

| Setting | Tokens per second | Peak GPU memory |
| --- | --- | --- |
| Best f16 setting of the sweep, 4 layers in RAM | 29.9 | 3787 MiB |
| llama.cpp automatic fit, 128 MiB margin | 25.3 | 3289 MiB |
| llama.cpp automatic fit, default 1024 MiB margin | 20.6 | 2387 MiB |
| llama.cpp `--moe-cache-fit` | 21.5 | 2347 MiB |
| Ollama defaults | 21.0 | 2379 MiB |

The first row was chosen by looking at the sweep, not by the planner. The Ollama row leaves
out its warm-up request, which loaded the model and ran at 11.6.

What this shows so far:

- Placement matters most. Four layers of experts in RAM ran about five times as fast as none.
- KV precision made no clear difference to speed at the same placement. Joint choice has not been
  shown to beat choosing placement alone on this file: with the planner's 200 MiB margin the
  placement-only choice is 22.6 and the joint choice 31.7, but with a 100 MiB margin they are 31.4
  and 31.7. The sweep moves four layers at a time, which exaggerates the first gap.
- Estimated GPU memory was 99 to 105 MiB above the measured peak in all 12 settings that fitted.
- After fitting on three f16 settings, the median speed error on the other nine was 10%, and the
  worst 29%.

**A correction made after seeing these numbers:** the evaluation first used a spilled run for
fitting, which made the planner choose a setting at 17.2 tokens per second. Spilled runs are now
excluded. The next sweep also measures every placement next to the memory limit, in shuffled order.
The planner and evaluation code are frozen before any other file is measured.

`p1000-olmoe/other` holds earlier dense-model runs used to derive the memory formula, and the output
of a first user trial. User folder names were removed from paths in these files.
