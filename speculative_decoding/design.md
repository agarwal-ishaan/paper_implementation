# Design: Speculative Decoding — Fast Inference from Transformers

Paper: Leviathan, Kalman, Matias (Google Research), "Fast Inference from Transformers via
Speculative Decoding" (ICML 2023, arXiv 2211.17192).
PDF: `speculative_decoding/Speculative Decoding - Fast Inference from Transformers.pdf`

## Context

Third paper implemented in this collection, and the first about *running* a model instead of
training one. No training is needed: both models are used as downloaded. It was picked because it
forces a real understanding of attention and the KV cache, which have to be built first.

## Core idea

A language model needs one full run per token. A small **draft** model guesses `gamma` tokens, and
the big **target** model scores all of them in a single run. Guess `x_i` is kept with probability
`min(1, p_i(x_i) / q_i(x_i))`, where `p` is the target's distribution and `q` is the draft's. At the
first rejection, the replacement is drawn from `norm(max(0, p - q))`. If every guess is kept, one
extra token is drawn from `p`. The output distribution is exactly the target's, for any draft model.

## What gets built

- `model.py`: GPT-2 from scratch (attention, blocks, tied output layer), a `KVCache` that can be
  rolled back, and a loader that copies in Hugging Face weights. HF supplies weights only.
- `decoding.py`: plain decoding with and without the cache, the paper's accept/reject rule
  (`verify`), the full speculative loop, and the paper's speed formulas.
- `benchmark.py`: the measurements. Every result is written to `results/` as it finishes.
- `test_model.py`, `test_decoding.py`: written before the code, on tiny random models, no downloads.
- `speculative_decoding.ipynb`: the walkthrough. `README.md`: the writeup.

## Models

- Draft: `distilgpt2` (82M). Main target: `gpt2-large` (774M). They share a tokenizer, which the
  method requires. The ratio is about 9x; the paper found about 100x works best, so the speedup here
  should be smaller than the paper's 2x-3x.
- `gpt2-medium` (355M) and `gpt2-xl` (1.56B) are also timed, to see how the size gap matters.

## Simplifications

- Batch size 1, as in the paper's timing runs.
- A fixed `gamma` per run. No beam search and no "lenience" (paper's Appendix A.4 and A.5).

## What has to be true at the end

1. The from-scratch GPT-2 gives the same logits as Hugging Face's.
2. Decoding with the cache gives the same tokens as without it.
3. With greedy decoding, speculative output matches the target's output token for token.
4. With sampling, the output distribution matches the target's (checked statistically).
5. Speed is measured, compared with the paper's formula, and reported even if it is disappointing.
