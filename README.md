# Paper Implementations

Working through a personal reading list of ML papers, one at a time — implementing each from
scratch and writing up what I learned, rather than just reading and moving on. Each subfolder
holds the paper PDF plus (once tackled) an implementation, tests, and a notebook walkthrough.

## Workflow

Each paper goes through the same loop:

1. **Design** — a short spec (`design.md`) covering the paper's core mechanism, what's being
   simplified relative to the paper's original compute budget, and what the demo needs to show.
2. **Plan** — a task-by-task implementation plan (`plan.md`), TDD-first: tests before
   implementation for anything with non-obvious logic.
3. **Implement** — the core mechanism as tested, importable Python (`model.py`, `train.py`, ...),
   not notebook-only code.
4. **Walkthrough** — a Jupyter notebook tying it together: paper explanation, the implementation,
   a real training run, and visualizations of what the mechanism is actually doing.

## Papers

| Paper | Folder | Status |
|---|---|---|
| Deep Networks with Stochastic Depth | [`stochastic_depth/`](stochastic_depth/) | ✅ implemented — [notebook](stochastic_depth/stochastic_depth.ipynb), [writeup](stochastic_depth/README.md) |
| LoRA | [`lora/`](lora/) | ✅ implemented — [notebook](lora/lora.ipynb), [writeup](lora/README.md) |
| Fast Inference from Transformers via Speculative Decoding | [`speculative_decoding/`](speculative_decoding/) | ✅ implemented — [notebook](speculative_decoding/speculative_decoding.ipynb), [writeup](speculative_decoding/README.md) |
| DistillBERT | [`DistillBERT/`](DistillBERT/) | 🚧 design + plan written, not yet implemented |
