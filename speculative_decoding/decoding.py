"""Plain decoding, and speculative decoding (Leviathan et al. 2023, Algorithm 1).

In the paper's notation: p = the target (big) model's distribution, q = the
draft (small) model's, gamma = guesses per round, alpha = acceptance rate.
Everything here works on one sequence at a time (batch size 1).
"""
from dataclasses import dataclass, field

import torch

from model import GPT, KVCache


@dataclass
class Result:
    tokens: list[int] = field(default_factory=list)  # new tokens only
    target_runs: int = 0
    guesses: list[list[int]] = field(default_factory=list)  # tokens guessed, per round
    accepted: list[int] = field(default_factory=list)  # guesses kept, per round

    @property
    def acceptance_rate(self) -> float:
        """Kept guesses / judged guesses (the paper's alpha).

        Guesses after the first rejection are thrown away without being
        judged, so counting them as rejected would make the draft look worse
        than it is.
        """
        kept = sum(self.accepted)
        rejections = sum(a < g for a, g in zip(self.accepted, map(len, self.guesses)))
        return kept / (kept + rejections) if kept + rejections else float("nan")


def to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Greedy decoding is sampling with all the probability on the top token,
    so temperature 0 needs no special case anywhere else (paper, Section 2.2)."""
    # In float16, torch.multinomial can return a token with zero probability.
    logits = logits.float()
    if temperature == 0:
        return torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
    return (logits / temperature).softmax(-1)


@torch.no_grad()
def generate(model: GPT, prompt: torch.Tensor, n_tokens: int, temperature: float = 0,
             use_cache: bool = True, generator=None) -> Result:
    """Ordinary decoding: one full model run per token."""
    tokens = prompt
    cache = KVCache.for_model(model, prompt.shape[1] + n_tokens) if use_cache else None
    for _ in range(n_tokens):
        unseen = tokens[:, cache.length:] if use_cache else tokens
        probs = to_probs(model(unseen, cache)[0, -1], temperature)
        token = torch.multinomial(probs, 1, generator=generator)
        tokens = torch.cat([tokens, token.view(1, 1)], dim=1)
    return Result(tokens[0, prompt.shape[1]:].tolist(), target_runs=n_tokens)


def verify(p: torch.Tensor, q: torch.Tensor, guesses: torch.Tensor, generator=None):
    """Decide how many guesses to keep, and draw the token that follows them.

    p: (gamma + 1, vocab), q: (gamma, vocab), guesses: (gamma,).
    Returns (number kept, next token), both as tensors still on the device.
    """
    gamma = len(guesses)
    # Keep guess x with probability min(1, p(x) / q(x)).
    index = guesses.view(-1, 1)
    ratio = (p[:gamma].gather(1, index) / q.gather(1, index)).view(-1)
    keep = torch.rand(gamma, device=p.device, generator=generator) < ratio
    # cumprod turns everything after the first rejection into 0.
    n = keep.long().cumprod(0).sum()

    # After a rejection, draw from what the draft under-counted: max(0, p - q).
    # If every guess was kept there is no q to subtract, so the extra row of
    # zeros leaves plain p.
    q = torch.cat([q, torch.zeros_like(p[:1])])
    leftover = (p[n] - q[n]).clamp(min=0)
    # Rounding can leave nothing over when p and q are almost equal; p is then
    # the right answer to within that rounding.
    leftover = torch.where(leftover.sum() > 0, leftover, p[n])
    # multinomial normalises the weights itself.
    return n, torch.multinomial(leftover, 1, generator=generator)


@torch.no_grad()
def speculative_generate(target: GPT, draft: GPT, prompt: torch.Tensor, n_tokens: int,
                         gamma: int, temperature: float = 0, generator=None) -> Result:
    result = Result()
    total = prompt.shape[1] + n_tokens
    tokens = prompt
    target_cache = KVCache.for_model(target, total)
    draft_cache = KVCache.for_model(draft, total)

    while tokens.shape[1] < total:
        # A round adds up to g + 1 tokens, so guess less when nearly finished.
        g = min(gamma, total - tokens.shape[1] - 1)

        # 1. The draft guesses g tokens, one at a time.
        guesses, q = tokens[:, :0], []
        unseen = tokens[:, draft_cache.length:]
        for _ in range(g):
            q.append(to_probs(draft(unseen, draft_cache)[0, -1], temperature))
            unseen = torch.multinomial(q[-1], 1, generator=generator).view(1, 1)
            guesses = torch.cat([guesses, unseen], dim=1)

        # 2. The target scores every guess in a single run.
        unseen = torch.cat([tokens[:, target_cache.length:], guesses], dim=1)
        p = to_probs(target(unseen, target_cache)[0, -(g + 1):], temperature)

        # 3. Keep the guesses that pass, plus one token from the target.
        q = torch.stack(q) if q else p[:0]
        n, next_token = verify(p, q, guesses[0], generator)
        # The only wait for the GPU in each round.
        n, *guessed = torch.cat([n.view(1), guesses[0]]).tolist()
        tokens = torch.cat([tokens, guesses[:, :n], next_token.view(1, 1)], dim=1)

        # 4. Forget the rejected guesses. The newest token has not been through
        # either model yet, so both caches stop just before it. After a fully
        # accepted round the draft is one more token behind: it never ran on
        # its own last guess.
        seen = tokens.shape[1] - 1
        target_cache.rollback(seen)
        draft_cache.rollback(min(seen, draft_cache.length))

        result.target_runs += 1
        result.guesses.append(guessed)
        result.accepted.append(n)

    result.tokens = tokens[0, prompt.shape[1]:].tolist()
    return result


def expected_tokens_per_run(alpha: float, gamma: int) -> float:
    """Average tokens gained per target run (paper, Equation 1)."""
    if alpha == 1:
        return gamma + 1
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def expected_speedup(alpha: float, gamma: int, c: float) -> float:
    """Predicted speedup (paper, Theorem 3.8). c = draft run time / target run time."""
    return expected_tokens_per_run(alpha, gamma) / (gamma * c + 1)


def best_gamma(alpha: float, c: float, largest: int = 50) -> int:
    """The gamma with the highest predicted speedup; 0 means do not speculate."""
    return max(range(largest + 1), key=lambda gamma: expected_speedup(alpha, gamma, c))
