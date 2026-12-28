# microLLM

**Run a private AI model that is a bit too big for your graphics card. One command, nothing to tune.**

[![CI](https://github.com/Anandharajan/microLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/Anandharajan/microLLM/actions/workflows/ci.yml)
[![Install](https://github.com/Anandharajan/microLLM/actions/workflows/install.yml/badge.svg)](https://github.com/Anandharajan/microLLM/actions/workflows/install.yml)
[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache_2.0-blue)](LICENSE)

![The same model answering at 22.3 tokens per second with llama.cpp's default settings, 26.9 when tuned by hand, and 27.8 with microLLM](docs/demo/before-after.gif)

**This is for you if** you have an older NVIDIA card with 4 to 8 GB of memory, you want your chats to
stay on your own computer, and the model you want does not quite fit.

When a model does not fit, part of it has to run from ordinary RAM. Which part makes a big difference
to the speed. microLLM looks at your computer and the model file, works out a good split, and starts
the model with [llama.cpp](https://github.com/ggml-org/llama.cpp).

## Install

**Windows**, in PowerShell or the Command Prompt:

```
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/Anandharajan/microLLM/main/install.ps1 | iex"
```

**Linux:**

```
curl -fsSL https://raw.githubusercontent.com/Anandharajan/microLLM/main/install.sh | sh
```

You need no Python, Git or administrator rights. With an NVIDIA card the download is 660 to 840 MB.

## Start

Open a new terminal, then:

```
microllm run
```

It picks a model for your computer, shows the expected speed, and asks before it downloads anything.
Then you can chat. To see what microLLM changes on *your* computer, compare it with llama.cpp's own
settings:

```
microllm demo
```

## What to expect

Measured on one old laptop with a 4 GB Quadro P1000 and 32 GB of RAM:

| Model | Download | Speed on the 4 GB card | Memory to fit all of it on the card |
| --- | --- | --- | --- |
| Qwen3 4B | 2.5 GB | 14 tokens/s | 3.3 GB |
| Granite 4.0 H Tiny (7B) | 4.2 GB | 24 tokens/s | 4.5 GB |
| OLMoE 7B | 4.2 GB | 28 tokens/s | 4.8 GB |
| Qwen3 8B, longer chat | 5.0 GB | 4 tokens/s | 5.9 GB |

*A token is about three quarters of an English word. All files are 4-bit (Q4_K_M). The chat length is
about 4,000 tokens, or 8,192 for Qwen3 8B. The last column is calculated.*

- **If everything fits on your card, microLLM will not make it faster.** That is the case for all four
  on a 6 GB card with nothing else open, except Qwen3 8B in the longer chat. On 6 and 8 GB cards it is
  meant for bigger models and longer chats.
- **Only this one card has been tested.** Numbers for other cards are estimates until you run
  `microllm bench`.

### How much faster?

| Compared with | microLLM writes |
| --- | --- |
| llama.cpp with its default settings | 22% to 25% faster |
| llama.cpp tuned by hand | 3% to 8% faster; 3% is within normal variation |
| llama.cpp defaults, very long chat (31,600 tokens) | almost 5 times faster, but the whole job took 12.3 instead of 14.3 minutes |

Most of the gain in long chats comes from llama.cpp's own compression, which microLLM switches on when
it helps. [See all results](docs/results.md), including the wrong predictions.

## Why the split matters

Pushing everything onto the graphics card can be the slowest choice of all:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sweet-spot-dark.svg">
  <img alt="Tokens per second for OLMoE on a 4 GB GPU: 18.1 with no expert layers on the GPU, 20.1 with 4, 22.6 with 8, 31.4 with 12, and 6.5 with all 16, when the GPU memory overflows" src="docs/figures/sweet-spot-light.svg" width="860">
</picture>

The best split changes with the model, the length of the chat and the free memory. microLLM works it
out before it downloads the model. [How it works](docs/how-it-works.md)

## More commands

```
microllm plan                      # show the choice without running it
microllm run -c 8k                 # room for a longer chat
microllm run --min-speed 15        # prefer a faster, smaller model file
microllm run path/to/model.gguf    # your own model file
microllm run owner/repo/file.gguf  # a file from Hugging Face
microllm run --serve               # an OpenAI-compatible API for your own programs
microllm bench                     # measure this computer for better estimates
```

`microllm run --help` lists every option.

## If something goes wrong

| Problem | Try this |
| --- | --- |
| `microllm` is not recognised | Open a new terminal. |
| Your graphics card is not found | Run `microllm doctor`. If it finds no card, update your NVIDIA driver. |
| It is slower than expected | Plug in your laptop, and close games, browsers and other programs that use the card. |
| "Nothing fits" | Ask for a shorter chat, such as `-c 2048`, or a smaller model. |
| Port 8080 is in use | Add `--port 8081`. |
| You want to remove it | Run `uv tool uninstall microllm-planner` and delete the `.microllm` folder in your home folder. Downloaded models stay in llama.cpp's own download folder. |

Still stuck? [Open an issue](https://github.com/Anandharajan/microLLM/issues/new).

## Good to know

- Only one NVIDIA card is used. With an AMD, Intel or Apple graphics chip, models run on the processor.
- Your chats stay on your computer. microLLM goes online to look up and download models.
- The predicted speed is for writing answers. Reading a very long text first can take minutes.
- This is an early version. Speed and compression loss are measured, but not how well models answer.

**Another tool may suit you better:** [Ollama](https://github.com/ollama/ollama) or
[LM Studio](https://lmstudio.ai) if your model already fits,
[llama.cpp](https://github.com/ggml-org/llama.cpp) if you like tuning by hand, or
[AirLLM](https://github.com/lyogavin/airllm) if the model is far bigger than your card and slow answers
are fine.

## Help test more cards

Run `microllm demo` and [post the output](https://github.com/Anandharajan/microLLM/issues/new?template=gpu-result.yml).
A result with no gain is as useful as a good one. To change the code, see [CONTRIBUTING.md](CONTRIBUTING.md).

The raw measurements and test scripts are in the
[research branch](https://github.com/Anandharajan/microLLM/tree/research).

Licensed under [Apache-2.0](LICENSE). Models have their own licences.
