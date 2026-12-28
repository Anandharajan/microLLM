# Contributing

## Share a result from your card

This is the most useful contribution, and needs no code.

1. Plug in your laptop, and close other programs that use the graphics card.
2. Run `microllm doctor` and check that it finds your card and llama.cpp.
3. Run `microllm demo --tuned`, and
   [post the output](https://github.com/Anandharajan/microLLM/issues/new?template=gpu-result.yml).

For full measurements of many settings, use the scripts in the
[research branch](https://github.com/Anandharajan/microLLM/tree/research).

## Change the code

```
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest
```

Tests need no graphics card and no llama.cpp. If you change the memory or speed formulas, update
`docs/how-it-works.md` and say which measurements the change is based on.
