# microLLM

**Run a language model that is bigger than your GPU's memory, with the settings chosen for you.**

microLLM looks at your GPU and RAM, reads the header of a model file, and works out which file,
KV cache precision and GPU/CPU split fit together. It then runs the model with an unmodified
[llama.cpp](https://github.com/ggml-org/llama.cpp) and shows the speed and memory you really got.

![The same model answering at 22.3 tokens per second with llama.cpp's default settings, 26.9 when tuned by hand, and 27.8 with microLLM](docs/demo/before-after.gif)

On a laptop with a 4 GB Quadro P1000, with models slightly too big for the card:

| Tokens per second | microLLM's choice | llama.cpp automatic fit | Automatic fit, tuned margin |
| --- | --- | --- | --- |
| OLMoE-1B-7B Q4_K_M | 27.8 | 22.3 | 26.9 |
| Granite 4.0 H Tiny Q4_K_M | 23.8 | 19.5 | 21.9 |

The lead over the default is real, but a tuned automatic fit comes close. [All results](results/README.md),
including where the planner was wrong.

> **Early version.** Only this one GPU has been tested. The numbers in a plan are estimates until
> you run `microllm bench` on your own machine.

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
only. You need no Python, Git or administrator rights. The download is 20 to 40 MB, or 660 to 840 MB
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

## How it decides

A mixture-of-experts model reads only a few experts per token, so its large expert tensors can sit
in RAM while attention and the KV cache stay on the GPU. Weights, KV cache and placement compete
for the same memory: a smaller KV cache can leave room for another layer of experts.
microLLM scores the combinations of these three with a cost model instead of running each
one. [docs/method.md](docs/method.md) gives the formulas and their limits.

## What it does not do yet

- Quality loss is measured only for three `olmoe-7b` files. Other files are ranked by model and bits
  per weight, and `--max-loss` finds no plan for them.
- Only one NVIDIA GPU is used. Other machines get CPU plans.
- Predicted speeds for a compressed KV cache were about 18% too high in the first test. That is
  corrected, but the correction is not checked on new models yet. A [second test](docs/kv-test.md)
  is under way.
- There is no speculative decoding.
- Speeds for GPUs other than the test machine are estimates from published memory bandwidth.

## Other tools

llama.cpp can place layers by itself (`--fit`), and [Ollama](https://github.com/ollama/ollama) and
[LM Studio](https://lmstudio.ai) are easier if your model already fits. microLLM is for the case
where it does not fit, and the choice of file and KV precision matters as much as the split.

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
