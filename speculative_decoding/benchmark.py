"""Measure speculative decoding on real models. Results go to results/*.json.

    python3 benchmark.py correct              # is the output really identical?
    python3 benchmark.py cost                 # how long one run of each model takes
    python3 benchmark.py cache                # what the KV cache saves
    python3 benchmark.py sweep gpt2-large     # speed and acceptance for each gamma
    python3 benchmark.py trace                # which guesses were kept, round by round

Do not run anything else on the GPU at the same time, and keep the computer awake
(on a Mac, start with `caffeinate -is`), or the timings are wrong.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from decoding import expected_tokens_per_run, generate, speculative_generate
from model import GPT, KVCache, load_pretrained

RESULTS = Path(__file__).parent / "results"
DRAFT = "distilgpt2"
TARGETS = ["gpt2-medium", "gpt2-large", "gpt2-xl"]
DTYPE = torch.float16  # for the timings; full-precision gpt2-xl is too big for 16 GB
GAMMAS = [1, 2, 3, 4, 6]
N_TOKENS = 64
PASSES = 3  # time everything this many times and keep the fastest

PROMPTS = {
    "history": "The history of the steam engine begins with",
    "story": "The old lighthouse keeper opened the door and saw",
    "news": "The city council voted on Tuesday to approve a plan that would",
    "code": "def fibonacci(n):\n    if n <= 1:\n        return n\n",
    "dialogue": "Teacher: What did you learn today?\nStudent:",
    "recipe": "To make a simple tomato soup, first",
}


def first_difference(a: list, b: list):
    """Index of the first mismatch, or None if the lists are the same."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def speedup_from_run_costs(alpha, gamma, draft_ms, plain_ms, check_ms) -> float:
    """The paper's Theorem 3.8 without its assumption that checking is free.

    draft_ms: one draft run. plain_ms: one target run on 1 token.
    check_ms: one target run on gamma + 1 tokens.
    """
    round_ms = gamma * draft_ms + check_ms
    return expected_tokens_per_run(alpha, gamma) * plain_ms / round_ms


class Bench:
    def __init__(self, target: str, dtype=DTYPE):
        from transformers import AutoTokenizer

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(DRAFT)
        self.target = load_pretrained(target, self.device, dtype)
        self.draft = load_pretrained(DRAFT, self.device, dtype)
        self.prompts = {
            name: self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
            for name, text in PROMPTS.items()
        }

    def sync(self):
        if self.device == "mps":
            torch.mps.synchronize()

    def timed(self, fn):
        self.sync()
        start = time.perf_counter()
        result = fn()
        self.sync()
        return result, time.perf_counter() - start

    def plain(self, prompt, temperature=0.0):
        return generate(self.target, prompt, N_TOKENS, temperature, generator=self.rng())

    def speculate(self, prompt, gamma, temperature=0.0):
        return speculative_generate(self.target, self.draft, prompt, N_TOKENS, gamma,
                                    temperature, self.rng())

    def rng(self):
        return torch.Generator(self.device).manual_seed(0)

    @torch.no_grad()
    def run_ms(self, model, n_new: int, context: int, use_cache=True, repeats=15) -> float:
        """Median time of one model run on `n_new` tokens after `context` others."""
        ids = torch.randint(0, 50_000, (1, context + n_new), device=self.device)
        cache = KVCache.for_model(model, context + n_new) if use_cache else None
        if use_cache:
            model(ids[:, :context], cache)

        def once():
            if use_cache:
                cache.rollback(context)
                model(ids[:, context:], cache)
            else:
                model(ids)

        once()
        return 1000 * statistics.median(self.timed(once)[1] for _ in range(repeats))


def save(name: str, data) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=1))
    print(f"saved results/{name}.json", flush=True)


def correct():
    """The three claims that must hold before any speed number means anything."""
    from transformers import GPT2LMHeadModel

    out = {}
    ids = torch.tensor([[464, 2106, 286, 262, 13325, 3113, 6140, 351]])
    hf = GPT2LMHeadModel.from_pretrained("gpt2-large").eval()
    with torch.no_grad():
        difference = (GPT.from_hf(hf)(ids) - hf(ids).logits).abs().max().item()
    out["largest_logit_difference_from_hugging_face"] = difference
    del hf

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    # Drawing from a one-token distribution must never return another token.
    one_hot = torch.zeros(50, 50_257, device=device)
    one_hot[:, 1234] = 1
    draws = torch.cat([torch.multinomial(one_hot, 1) for _ in range(200)])
    out["wrong_draws_out_of_10000"] = int((draws != 1234).sum())

    # None = every token identical. In half precision two almost equally likely
    # tokens can swap places, because scoring tokens together or one by one
    # rounds differently.
    out["greedy_first_difference"] = {}
    for dtype in (torch.float32, torch.float16):
        bench = Bench("gpt2-large", dtype)
        out["greedy_first_difference"][str(dtype)] = {
            name: first_difference(bench.plain(p).tokens, bench.speculate(p, gamma=4).tokens)
            for name, p in bench.prompts.items()
        }
        del bench
    print(json.dumps(out, indent=1))
    save("correct", out)


def cost():
    out = {"new_tokens": [1, 2, 3, 4, 5, 7, 9, 13, 17], "context": 64, "target_ms": {}}
    for name in TARGETS:
        bench = Bench(name)
        out["target_ms"][name] = [bench.run_ms(bench.target, n, 64) for n in out["new_tokens"]]
        out["draft_ms"] = bench.run_ms(bench.draft, 1, 64)
        print(name, [round(x, 1) for x in out["target_ms"][name]], round(out["draft_ms"], 1))
        del bench
    save("cost", out)


def cache():
    bench = Bench("gpt2-large")
    out = {"context": [16, 64, 128, 256, 512, 768]}
    for label, use_cache in (("with_cache_ms", True), ("without_cache_ms", False)):
        out[label] = [bench.run_ms(bench.target, 1, c, use_cache, 5) for c in out["context"]]
        print(label, [round(x, 1) for x in out[label]])
    save("cache", out)


def sweep(target: str):
    bench = Bench(target)
    warm_up = next(iter(bench.prompts.values()))
    bench.plain(warm_up)
    bench.speculate(warm_up, gamma=max(GAMMAS))

    # Full passes over everything, so that repeats of one setting are minutes
    # apart and a slow spell on the computer cannot hit all of them.
    plain, fast, results = {}, {}, {}
    for number in range(PASSES):
        for temperature in (0.0, 1.0):
            for name, prompt in bench.prompts.items():
                key = (name, temperature)
                _, seconds = bench.timed(lambda: bench.plain(prompt, temperature))
                plain.setdefault(key, []).append(seconds)
                for gamma in GAMMAS:
                    results[(*key, gamma)], seconds = bench.timed(
                        lambda: bench.speculate(prompt, gamma, temperature)
                    )
                    fast.setdefault((*key, gamma), []).append(seconds)
        print(f"{target}: pass {number + 1} of {PASSES} done", flush=True)

    save(f"sweep_{target}", {"target": target, "n_tokens": N_TOKENS, "runs": [
        {
            "prompt": name, "temperature": temperature, "gamma": gamma,
            "plain_seconds": min(plain[name, temperature]), "seconds": min(fast[key]),
            "all_plain_seconds": plain[name, temperature], "all_seconds": fast[key],
            "target_runs": result.target_runs, "accepted": result.accepted,
            "guessed": [len(g) for g in result.guesses],
        }
        for key, result in results.items() for name, temperature, gamma in [key]
    ]})


def trace():
    bench = Bench("gpt2-large")
    result = bench.speculate(bench.prompts["history"], gamma=4)
    words = lambda ids: [bench.tokenizer.decode(i) for i in ids]
    rounds, start = [], 0
    for guesses, n in zip(result.guesses, result.accepted):
        rounds.append({
            "kept": words(guesses[:n]), "rejected": words(guesses[n:n + 1]),
            "from_target": words(result.tokens[start + n:start + n + 1]),
        })
        start += n + 1
    save("trace", {"prompt": PROMPTS["history"], "rounds": rounds})


if __name__ == "__main__":
    parts = {"correct": correct, "cost": cost, "cache": cache, "sweep": sweep, "trace": trace}
    wall, awake = time.time(), time.perf_counter()  # only the first one counts sleep
    parts[sys.argv[1]](*sys.argv[2:])
    asleep = (time.time() - wall) - (time.perf_counter() - awake)
    if asleep > 1:
        print(f"WARNING: the computer slept for {asleep:.0f}s, so these timings are unreliable")
