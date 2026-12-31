# Speculative Decoding: Fast Inference from Transformers

Implementation and walkthrough of ["Fast Inference from Transformers via Speculative Decoding"](Speculative%20Decoding%20-%20Fast%20Inference%20from%20Transformers.pdf) (Leviathan, Kalman, Matias, Google Research, ICML 2023).

## The idea

A language model writes one token at a time, and each token needs a full run of the model. Scoring
several tokens in one run costs about the same as scoring one, but those tokens have to exist first.

So a small **draft** model guesses the next few tokens, and the big **target** model checks them all
in a single run:

```
Text so far:   The cat sat
Draft:         on   the   sofa   and     (4 quick guesses)
Target:        ok   ok    no -> "mat"    (1 run)
Result:        The cat sat on the mat    (3 tokens from 1 run)
```

The output is **exactly** what the target would have written alone, for any draft model. A guess `x`
is kept with probability `min(1, p(x) / q(x))`, where `p` is the target's distribution and `q` the
draft's. After a rejection, the replacement is drawn from `max(0, p - q)`: the words the draft did not
suggest often enough. The two parts add up to exactly `p`:

![Wrong guesses in, the big model's distribution out](results/accept_reject.png)

## What's in this folder

| File | Purpose |
|---|---|
| `model.py` | GPT-2 from scratch (attention, blocks, tied output layer) with a `KVCache` that can roll back; loads Hugging Face weights |
| `decoding.py` | Plain decoding, the accept/reject rule (`verify`), the full loop (`speculative_generate`), the paper's speed formulas |
| `benchmark.py` | Every measurement below, saved to `results/*.json` |
| `plots.py` | Charts and the summary table, from the saved results |
| `test_model.py`, `test_decoding.py`, `test_benchmark.py` | 58 tests on tiny random models; no downloads |
| `speculative_decoding.ipynb` | The walkthrough, step by step, with questions to check yourself |
| `design.md`, `plan.md` | The design and the order it was built in |

Draft: DistilGPT-2 (82M). Targets: GPT-2 Medium (355M), Large (774M) and XL (1.56B). Nothing is trained.

## Running it

```bash
python3 -m pytest -q                              # about 20 seconds
python3 plots.py                                  # table and charts from saved results
caffeinate -is python3 benchmark.py sweep gpt2-large   # re-measure one part
```

The notebook needs GPT-2 Large (3 GB download). Re-running every benchmark also needs Medium and XL
(8 GB more) and about 25 minutes with nothing else using the GPU.

## Results

Measured on an M2 Pro with 16 GB, in Low Power Mode, half precision, 64 new tokens for each of 6
prompts.

| Target | Size vs. draft | Guesses kept (alpha) | Best speedup, greedy | Best speedup, sampling |
|---|---|---|---|---|
| Medium (355M) | 4x | 67% / 63% | 1.18x | 1.11x |
| Large (774M) | 9x | 69% / 62% | 1.38x | 1.31x |
| XL (1.56B) | 19x | 70% / 58% | **1.54x** | 1.38x |

Guesses kept: greedy / sampling. Best over 1, 2, 3, 4 and 6 guesses per round. Plain decoding, the
baseline, also uses the KV cache.

![Speedup by number of guesses per round](results/speedup_by_gamma.png)

**What the numbers say**

- **It works, and the win grows with the size gap**: at best 1.18x with Medium, 1.38x with Large and
  1.54x with XL, all with greedy decoding.
- **It is less than the paper's 2x-3x, for a reason the paper gives.** It recommends a draft about
  100 times smaller than the target. XL is only 19 times bigger than this draft and Medium only 4, so
  the draft's own runs eat much of the gain (`c` is 0.16 to 0.32 here; the paper's best had 0.02).
- **More guesses are not better.** Two or three per round is best here. Past that, most of the extra
  guesses are thrown away, and every one costs a draft run. Guess too many and it is slower than not
  speculating at all.
- **Greedy beats sampling**, as in the paper: two models agree more often on the single most likely
  token than on a random draw.
- **Predictable text gains most.** With XL and three guesses, speedups range from 1.13x to 2.25x
  depending on the prompt, and the highest is the code prompt.
- **Measured speed is about 10% below the formula.** The formula counts only model runs. Picking tokens
  and running the accept/reject rule add a few milliseconds per round.

![Predicted against measured speedup](results/predicted_vs_measured.png)

### The output really is the same

- The from-scratch GPT-2 Large matches Hugging Face's logits to within 0.00004.
- Greedy decoding with Large gives **identical tokens on all 6 prompts** in full precision.
- In half precision, 5 of 6 match. In the sixth, two tokens are almost tied (11.6228 against
  11.6225), and rounding decides the winner differently when tokens are scored together or one by
  one. So "exact" means exact up to rounding.
- With sampling, outputs cannot be compared token by token, so the tests compare 3,000 samples with
  the exact probability of all 64 possible outcomes on a tiny model.

### The KV cache comes first

Without a cache, every new token re-processes the whole text. With 768 tokens of text, GPT-2 Large
needs 356 ms for the next token without the cache and 25 ms with it:

![Time for the next token with and without the KV cache](results/kv_cache.png)

### The assumption behind the paper holds here

Scoring 5 tokens in one run takes at most 9% longer than scoring one. At 17 tokens XL takes about 50%
longer, which is still far cheaper than 17 runs:

![Time for one run of the big model by number of tokens scored](results/run_cost.png)

On this machine's CPU it does **not** hold. In a quick check there, scoring 5 tokens took more than
twice as long as scoring one, and speculative decoding was slower than plain in 3 of 4 runs.

### Which guesses are kept

Each line is one run of the big model, like the paper's Figure 1. The draft gets the predictable words
and misses where the text could go many ways, such as a name:

![Kept, rejected and corrected tokens round by round](results/trace.png)

## What went wrong along the way

- **Half precision broke the sampler.** `torch.multinomial` on float16 can return a token with zero
  probability. A code review caught it, not my tests. Probabilities are now always computed in float32.
- **A growing cache is slow on Apple's GPU.** It compiles code for every new tensor size, and a cache
  that grows by one token makes a new size at every step. A fixed-size cache with a mask was up to
  20% faster and made the first run almost as fast as later ones.
- **The first two sets of timings were wrong.** The laptop went to sleep during one, and another job
  was running during the other. The benchmark now warns about sleep and spreads its repeats out.
- **The first tests were too easy.** The tiny random model repeated one token forever, which any draft
  can guess. A test that checks the *difficulty* of the other tests exposed it.

## Limits

One sequence at a time, a fixed number of guesses per round, no stop token, and a draft only 4 to 19
times smaller than its target. The paper found about 100 times works best.
