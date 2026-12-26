# Contributing

The most useful contribution is a measurement from a GPU that is not in `results/` yet.

## Share a measurement

1. Plug in a laptop, and close other programs that use the GPU.
2. Run `microllm doctor` and check that it finds your GPU and llama.cpp.
3. Run the sweep on at least one file that does not fit in your GPU's memory:

   ```
   python experiments/sweep.py results/my-gpu MODEL.gguf
   python experiments/evaluate.py results/my-gpu
   python experiments/report.py results/my-gpu
   ```

4. Open a pull request with the folder. Leave failed and slow settings in. The files contain local
   paths, so remove your user name from them first.

## Change the code

```
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest
```

Tests need no GPU and no llama.cpp. If you change the memory or speed formulas, update
`docs/method.md` and say which measurements the change is based on.
