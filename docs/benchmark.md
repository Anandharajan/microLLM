# Benchmark: task scores and time

> **Status: not finished, so no scores are reported.** The run was stopped on 27 December 2026 because
> the laptop was needed. It had 70 of 2,100 answers, all from the first setup and all on GSM8K, which
> is too few to compare anything. The questions and the script are here for a later run. The rest of
> this page is the plan as it was written before the run.

Written on 27 December 2026, before any of these runs. The questions, prompts, scoring and setups are
fixed in `experiments/benchmark.py`, and the drawn questions are committed before the first answer.

## Question

What do the settings mean for real tasks, and how many correct answers does a user get per hour?

## What runs

OLMoE-1B-7B on the test laptop (Quadro P1000, 4 GB), 4,096 tokens of context, one question at a time.

| Setup | File | KV cache | Placement |
| --- | --- | --- | --- |
| llama.cpp defaults | Q4_K_M | f16 | chosen by llama.cpp; only the context and one slot are set |
| microLLM's choice | Q4_K_M | f16 | planner |
| q8_0 cache | Q4_K_M | q8_0 | planner |
| q4_0 cache | Q4_K_M | q4_0 | planner |
| larger file | Q8_0 | f16 | planner |
| smaller file | Q3_K_M | f16 | planner |

The planner uses no speed measurement from the machine. Its settings are chosen once, before the first
setup, and saved in `options.json`.

| Task | Questions | Scoring |
| --- | --- | --- |
| [GSM8K](https://github.com/openai/grade-school-math) | 100, drawn at random | the number after the last "Answer:", or else the last number |
| [MMLU](https://github.com/hendrycks/test) | 200, drawn at random over all 57 subjects | the letter; the output is limited to A, B, C or D |
| Lookup | 50, ten on each of five made-up lists of about 3,500 tokens | exactly one bay named, and the right one |

Temperature 0, seed 1, no examples in the prompts.

## Rules

- All setups answer the same questions. All scores are reported, whatever they show.
- Scores come with 95% intervals and a paired test against microLLM's choice. With 100 questions, only
  large differences, roughly 10 points or more, can be told apart. "No difference found" does not mean
  that there is none.
- The first two setups use the same file and cache format. Their scores should agree apart from small
  numerical differences; the gain between them is time.
- The setups run one after the other in a fixed order, once each. The clock log guards against
  slowdowns, with the stop and resume rules of the [second test](kv-test.md). After a stop, the answers
  given since the clock fell are moved to a separate file and asked again, whatever they say.
- Published scores of other models use other prompts, so they are not compared directly.

## Fixed inputs

`results/p1000-benchmark/questions.json` was committed before any answer existed. SHA-256 with LF line
ends, as here: `22d42f7f7cdb3e48ad33e299c4878d768381576508baf439690e3892b8d9d8b5`; as written on Windows: `68bd8d124209037ab1afc56b664b97dd1f720447a5416c8e34ed80a0d47ce8b3`. Its sources: the GSM8K test file, whose hash is
checked by the script, and the MMLU archive with SHA-256
`bec563ba4bac1d6aaf04141cd7d1605d7a5ca833e38f994051e818489592989b`.

## Run it

```
python experiments/benchmark.py prepare results/p1000-benchmark GSM8K_test.jsonl MMLU_data.tar
python experiments/benchmark.py run results/p1000-benchmark MODELS_FOLDER
python experiments/benchmark.py report results/p1000-benchmark
```

The licences of both question sets are in [THIRD_PARTY.md](../THIRD_PARTY.md).
