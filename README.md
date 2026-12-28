> **This is the research archive of microLLM.** It holds the raw measurements, test rules and scripts
> behind the [results](https://github.com/Anandharajan/microLLM/blob/main/docs/results.md). To use the
> program, go to the [main branch](https://github.com/Anandharajan/microLLM). Start here with
> [results/README.md](results/README.md). The code here is the version of 27 December 2026.

# microLLM

**Run a private AI model that is too big for your graphics card. One command, no settings to learn.**

[![CI](https://github.com/Anandharajan/microLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/Anandharajan/microLLM/actions/workflows/ci.yml)
[![Install](https://github.com/Anandharajan/microLLM/actions/workflows/install.yml/badge.svg)](https://github.com/Anandharajan/microLLM/actions/workflows/install.yml)
[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache_2.0-blue)](LICENSE)

![The same model answering at 22.3 tokens per second with llama.cpp's default settings, 26.9 when tuned by hand, and 27.8 with microLLM](docs/demo/before-after.gif)

**This is for you if** you have an older laptop or desktop GPU with 4 to 8 GB, you want your chats to
stay on your own computer, and the model you want does not quite fit.

- **Nothing to tune.** microLLM reads your hardware and the model file, then picks the file, the
  memory format and the GPU/CPU split together.
- **Measured, not promised.** `microllm demo` runs the default settings and microLLM's on *your*
  computer and prints both speeds, even when there is no gain.
- **Standard parts.** It runs an unmodified [llama.cpp](https://github.com/ggml-org/llama.cpp) and can
  serve an OpenAI-compatible API to your own programs.

[Install](#install) · [Why it matters](#why-the-settings-matter) · [Results](#results) ·
[How it works](#how-it-works) · [Share your GPU's result](#help-test-more-gpus)

> **Early version.** Only one GPU, a 4 GB Quadro P1000, has been tested. The numbers in a plan are
> estimates until you run `microllm bench` on your own machine.

## Install

**Windows**, in PowerShell or the Command Prompt:

```
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/Anandharajan/microLLM/main/install.ps1 | iex"
```

**Linux and Apple silicon Macs:**

```
curl -fsSL https://raw.githubusercontent.com/Anandharajan/microLLM/main/install.sh | sh
```

This one command installs microLLM and the llama.cpp build it was tested with, for your user account
only. You need no Python, Git or administrator rights. The download is under 30 MB, or 660 to 840 MB
with an NVIDIA card. The scripts are short: read [install.ps1](install.ps1) or
[install.sh](install.sh) first if you like. They also say how to remove everything.

Then open a new terminal and compare for yourself:

```
microllm demo
```

It runs one model with llama.cpp's defaults and then with microLLM's settings, on your computer, and
prints both speeds. It asks before it downloads the model (3 to 8 GB). Expect no difference if the
model fits in your GPU anyway.

<details>
<summary>Install by hand</summary>

With Python 3.10 or newer and Git:

```
pip install git+https://github.com/Anandharajan/microLLM
microllm setup
```

`microllm setup` downloads llama.cpp. To use your own build, put it on `PATH` or set
`MICROLLM_LLAMA_DIR` to its folder. The package is not on PyPI; `pip install microllm` gets you a
different project.

</details>

## Why the settings matter

When a model does not fit, some of it has to stay in ordinary RAM. The obvious fix, pushing everything
onto the GPU, can be the slowest choice of all:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sweet-spot-dark.svg">
  <img alt="Tokens per second for OLMoE on a 4 GB GPU: 18.1 with no expert layers on the GPU, 20.1 with 4, 22.6 with 8, 31.4 with 12, and 6.5 with all 16, when the GPU memory overflows" src="docs/figures/sweet-spot-light.svg" width="860">
</picture>

Same model, same laptop, nearly five times the speed between the worst and the best split. The
right number changes with the model, the context length and the free memory. microLLM works it out
before anything is downloaded.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/speed-dark.svg">
  <img alt="Tokens per second. OLMoE: microLLM 27.8, llama.cpp tuned by hand 26.9, llama.cpp defaults 22.3. Granite: 23.8, 21.9 and 19.5" src="docs/figures/speed-light.svg" width="860">
</picture>

microLLM wrote answers 25% and 22% faster than llama.cpp's defaults, and read prompts 14% and 18%
faster. Both files kept an uncompressed KV cache. "Defaults" means that we set only the
context length and one chat at a time; llama.cpp picked everything else, including how much GPU
memory to leave free. If you already know which margin to set (`-fitt 128`), the writing lead shrinks
to 3%, which is within normal variation, and 8%.

### Long conversations

The model's memory of the conversation (the KV cache) grows with its length. Compressing it helps
once it no longer fits on the GPU beside the model, and not before:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/long-context-dark.svg">
  <img alt="Writing speed with an uncompressed and a q8_0 cache. Qwen3-4B: 14.2 and 12.7 tokens per second at 4,096 tokens, 2.3 and 7.1 at 16,384, 0.7 and 2.4 at 32,768. Qwen3-8B: 2.5 and 4.0 at 8,192, 1.2 and 2.6 at 16,384" src="docs/figures/long-context-light.svg" width="860">
</picture>

That advice is common among llama.cpp users, and the compression is llama.cpp's own. microLLM
calculates where the line is for your model and your GPU, and then picks the split. A whole job, with
Qwen3-4B, a 31,600-token list and four questions about it:

| | Traditional: llama.cpp defaults | llama.cpp, q8_0 cache, 128 MiB margin | microLLM |
| --- | --- | --- | --- |
| Reading the list once | 11.1 min | 11.8 min | 11.7 min |
| Writing the answers | 0.51 tokens/s | 2.23 tokens/s | 2.49 tokens/s |
| The whole job | 14.3 min | 12.4 min | 12.3 min |
| GPU memory used | 2.2 GB | 3.2 GB | 3.6 GB |
| Quality loss of the cache, nats per token | reference | 0.0009 | 0.0009 |
| Facts found in the list | 2 of 8 | 3 of 8 | 3 of 8 |

- **Writing is almost five times faster than with the defaults, but reading is not.** The first
  reading takes minutes and was about 5% slower. The longer the answers, the more you gain.
- Most of the gain is compression. Against automatic fit with the same compression, microLLM wrote
  12% faster here, and 10% faster with Qwen3-8B, in three repeats each.
- This 4 GB laptop is too slow for comfortable chats at 32,768 tokens, and this small model found few
  of the facts, with any settings. [Read every answer](results/p1000-examples/report.md), wrong ones
  included.

[All results](results/README.md), including where the planner was wrong.

## Use

```
microllm plan                              # choose a model and settings for this machine
microllm run                               # the same, then download, start and chat
microllm run olmoe-7b -c 2048 -p "Why is the sky blue?"
microllm plan path/to/model.gguf --vram 4  # any GGUF file, with a memory limit in GB
microllm plan owner/repo/file.gguf         # a Hugging Face file; only its header is read
microllm run olmoe-7b --serve              # an OpenAI-compatible server on port 8080
microllm demo olmoe-7b                     # llama.cpp's defaults against microLLM's settings
microllm bench olmoe-7b                    # measure this machine; later plans use the result
```

Useful options:

| Option | Meaning |
| --- | --- |
| `-c, --context` | Context length to reserve memory for. Default 4096. |
| `--min-speed` | Slowest speed you accept, in tokens per second. Default 5. |
| `--min-kv` | Lowest KV cache precision to consider: `f16`, `q8_0` (default) or `q4_0`. |
| `--max-loss` | Take the fastest plan whose *measured* quality loss is within this limit. |
| `--vram`, `--ram` | Use less memory than is free. |
| `--yes` | Let `run` and `bench` download a model without asking. |
| `--json` | Machine-readable output for `plan`, `bench` and `doctor`. |

If the model still runs out of GPU memory while loading, or a Windows driver spills it into slow
shared memory, `run` moves two layers off the GPU and tries again.

## How it works

<img alt="Architecture of microLLM: the planner searches weight file, KV cache format and expert placement together, checks a quality limit, a memory model and a time model, and starts unmodified llama.cpp" src="docs/figures/architecture.svg" width="100%">

*Blue boxes are built in this project; the dashed panel is unmodified llama.cpp. Without measured
quality data, step 2 is skipped and files are ranked by precision, subject to a minimum speed.*

A mixture-of-experts model reads only a few experts per token, so its large expert tensors can sit
in RAM while attention and the KV cache, the model's memory of the conversation, stay on the GPU.
Weights, KV cache and placement compete for the same space: a smaller KV cache can leave room for
another layer of experts. microLLM scores the combinations of these three with a cost model instead
of running each one. We did not find another system that makes these three choices together.
[docs/method.md](docs/method.md) gives the formulas and their limits.

## What it does not do yet

- `--max-loss` works only for three `olmoe-7b` files, the ones with quality data in the package. Other
  files are ranked by model and bits per weight.
- Only one NVIDIA GPU is used. Other machines get CPU plans.
- Predicted speeds were far too high for layers with a long, uncompressed cache in RAM. That is
  corrected with data from one laptop, and not checked on another machine.
- Reading speed is not predicted, only writing speed.
- The memory estimate was 20 to 175 MiB too low for the two Qwen3 models. The safety margin of 200 MiB
  covered it, but only just. If a model still does not fit, `run` moves layers off the GPU.
- Speed and quality loss are measured, but there are no task scores. A planned benchmark was stopped
  early, with too few answers to report.
- There is no speculative decoding.
- Speeds for GPUs other than the test machine are estimates from published memory bandwidth.

## Which tool should I use?

| Your situation | A good choice |
| --- | --- |
| The model fits in your GPU | [Ollama](https://github.com/ollama/ollama) or [LM Studio](https://lmstudio.ai) |
| You want to know which models suit your computer | [llmfit](https://github.com/AlexsJones/llmfit) or [whichllm](https://github.com/andyyyy64/whichllm) |
| You like tuning by hand | [llama.cpp](https://github.com/ggml-org/llama.cpp) with `--fit` and a smaller margin |
| The model is a bit too big and you want good settings without tuning | **microLLM** |
| The model is far bigger than your GPU, and slow answers are fine | [AirLLM](https://github.com/lyogavin/airllm) |

We have measured microLLM only against llama.cpp and Ollama's defaults.

## Help test more GPUs

One GPU is not enough to trust a planner. If you have another one, run `microllm demo` and
[post the output](https://github.com/Anandharajan/microLLM/issues/new?template=gpu-result.yml). It
takes a few minutes after the model download, and a result with no gain is as useful as a good one.
To follow new GPU results, watch or star the repository.

## Reproduce the measurements

These scripts are in the repository, not in the installed package, so clone it first.

```
python experiments/sweep.py results/my-machine Q8_0.gguf Q4_K_M.gguf Q3_K_M.gguf
python experiments/quality.py results/my-machine text.txt Q8_0.gguf Q8_0.gguf Q4_K_M.gguf Q3_K_M.gguf
python experiments/evaluate.py results/my-machine
python experiments/report.py results/my-machine
```

See [CONTRIBUTING.md](CONTRIBUTING.md) to share results from your GPU.

## Develop

```
pip install -e ".[dev]"
pytest && ruff check .
```

Licensed under [Apache-2.0](LICENSE). Models have their own licences.
