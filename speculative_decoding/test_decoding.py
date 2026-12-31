import copy
import itertools

import pytest
import torch

from decoding import (
    Result,
    best_gamma,
    expected_speedup,
    expected_tokens_per_run,
    generate,
    speculative_generate,
    to_probs,
    verify,
)
from model import GPT, GPTConfig

TINY = GPTConfig(vocab_size=50, max_positions=64, d_model=24, n_layers=2, n_heads=4)


def random_model(seed, config=TINY):
    torch.manual_seed(seed)
    model = GPT(config).eval()
    with torch.no_grad():
        # Freshly initialised blocks are so weak that the model just repeats
        # its last token, which any draft can guess. This makes output varied.
        for p in model.blocks.parameters():
            p.mul_(4)
    return model


def noisy_copy(model, noise, seed=5):
    """A draft that agrees with the target sometimes, but not always."""
    torch.manual_seed(seed)
    model = copy.deepcopy(model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(noise * p.std() * torch.randn_like(p))
    return model


@pytest.fixture
def target():
    return random_model(0)


@pytest.fixture
def prompt():
    return torch.tensor([[3, 14, 15, 9, 2]])


def chi_square(counts, probs):
    expected = probs * counts.sum()
    return (((counts - expected) ** 2) / expected).sum().item()


# --- turning logits into a distribution --------------------------------------


def test_temperature_zero_puts_all_probability_on_the_top_token():
    probs = to_probs(torch.tensor([[1.0, 3.0, 2.0]]), temperature=0)
    assert probs.tolist() == [[0.0, 1.0, 0.0]]


def test_temperature_one_is_plain_softmax():
    logits = torch.tensor([[1.0, 3.0, 2.0]])
    torch.testing.assert_close(to_probs(logits, temperature=1), logits.softmax(-1))


def test_temperature_divides_the_logits():
    logits = torch.tensor([[1.0, 3.0, 2.0]])
    torch.testing.assert_close(to_probs(logits, 0.5), torch.softmax(logits * 2, -1))


def test_half_precision_logits_become_full_precision_probabilities():
    # torch.multinomial can return zero-probability tokens in float16.
    for temperature in (0, 1.0):
        assert to_probs(torch.randn(2, 8).half(), temperature).dtype == torch.float32


# --- plain decoding ----------------------------------------------------------


def test_cache_does_not_change_greedy_output(target, prompt):
    slow = generate(target, prompt, 30, use_cache=False)
    fast = generate(target, prompt, 30, use_cache=True)
    assert slow.tokens == fast.tokens
    assert len(fast.tokens) == 30
    assert fast.target_runs == 30


# --- the accept/reject rule --------------------------------------------------


def test_every_guess_is_kept_when_the_models_agree():
    p = torch.rand(5, 8).softmax(-1)
    for _ in range(200):
        n, _ = verify(p, p[:4], torch.tensor([0, 1, 2, 3]))
        assert n.item() == 4


def test_a_token_the_target_rules_out_is_never_kept():
    p = torch.tensor([[0.0, 1.0], [0.5, 0.5]])
    q = torch.tensor([[1.0, 0.0]])
    for _ in range(200):
        n, token = verify(p, q, torch.tensor([0]))
        assert (n.item(), token.item()) == (0, 1)


def test_nothing_after_the_first_rejection_is_kept():
    ruled_out = [0.0, 1.0]
    p = torch.tensor([[1.0, 0.0], ruled_out, [1.0, 0.0], [1.0, 0.0]])
    q = torch.tensor([[1.0, 0.0]] * 3)
    n, token = verify(p, q, torch.tensor([0, 0, 0]))
    assert (n.item(), token.item()) == (1, 1)


def test_kept_or_replaced_token_follows_the_target_distribution():
    # The example from the walkthrough: mat / floor / roof.
    q = torch.tensor([[0.8, 0.1, 0.1]])
    p = torch.tensor([[0.5, 0.3, 0.2], [1 / 3, 1 / 3, 1 / 3]])
    generator = torch.Generator().manual_seed(0)
    counts, kept, trials = torch.zeros(3), 0, 20_000
    for _ in range(trials):
        guess = torch.multinomial(q[0], 1, generator=generator)
        n, token = verify(p, q, guess, generator)
        kept += n.item()
        counts[guess if n.item() == 1 else token] += 1
    assert chi_square(counts, p[0]) < 18.4  # 99.99th percentile, 2 degrees of freedom
    assert kept / trials == pytest.approx(0.7, abs=0.015)  # sum of min(p, q)


def test_rounding_that_leaves_nothing_over_does_not_crash():
    # p and q can round to nearly the same values, so that p <= q everywhere.
    p = torch.tensor([[0.5, 0.0], [0.5, 0.5]])
    q = torch.tensor([[1.0, 0.0]])
    generator = torch.Generator().manual_seed(0)
    results = [verify(p, q, torch.tensor([0]), generator) for _ in range(50)]
    assert {n.item() for n, _ in results} == {0, 1}
    assert all(token.item() == 0 for n, token in results if n.item() == 0)


# --- speculative decoding ----------------------------------------------------


@pytest.mark.parametrize("gamma", [1, 2, 4, 7])
@pytest.mark.parametrize("draft_kind", ["identical", "similar", "unrelated"])
def test_greedy_output_is_exactly_the_targets(target, prompt, gamma, draft_kind):
    draft = {
        "identical": target,
        "similar": noisy_copy(target, 0.05),
        "unrelated": random_model(99),
    }[draft_kind]
    plain = generate(target, prompt, 40)
    fast = speculative_generate(target, draft, prompt, 40, gamma=gamma)
    assert fast.tokens == plain.tokens
    assert fast.target_runs <= plain.target_runs


def test_similar_draft_is_right_only_sometimes(target, prompt):
    # Guards the test above: it must use varied text and partly accepted rounds.
    result = speculative_generate(target, noisy_copy(target, 0.05), prompt, 40, gamma=4)
    assert len(set(result.tokens)) > 5
    assert 0 < result.acceptance_rate < 1
    assert any(0 < a < g for a, g in zip(result.accepted, map(len, result.guesses)))


def test_a_perfect_draft_gives_gamma_plus_one_tokens_per_run(target, prompt):
    result = speculative_generate(target, target, prompt, 40, gamma=4)
    assert result.target_runs == 8  # 40 tokens / (4 guesses + 1 bonus)
    assert result.acceptance_rate == 1.0


def test_every_round_is_recorded(target, prompt):
    result = speculative_generate(target, noisy_copy(target, 0.05), prompt, 40, gamma=4)
    rebuilt = 0
    for guesses, n in zip(result.guesses, result.accepted):
        assert guesses[:n] == result.tokens[rebuilt:rebuilt + n]
        if n < len(guesses):
            assert guesses[n] != result.tokens[rebuilt + n]  # rejected, so replaced
        rebuilt += n + 1
    assert rebuilt == 40


def test_guesses_nobody_judged_do_not_count_against_the_draft():
    # Round 1: one kept, one rejected, two never judged. Round 2: all four kept.
    assert Result(guesses=[[7] * 4, [7] * 4], accepted=[1, 4]).acceptance_rate == pytest.approx(5 / 6)


@pytest.mark.parametrize("n_tokens", [1, 2, 5, 6, 13])
def test_returns_exactly_the_requested_number_of_tokens(target, prompt, n_tokens):
    result = speculative_generate(target, target, prompt, n_tokens, gamma=4)
    assert len(result.tokens) == n_tokens


@pytest.mark.parametrize("temperature", [1.0, 0.6])
@pytest.mark.parametrize("method", ["plain", "speculative"])
def test_sampled_output_follows_the_target_distribution(method, temperature):
    config = GPTConfig(vocab_size=4, max_positions=8, d_model=8, n_layers=1, n_heads=2)
    target, draft = random_model(1, config), random_model(2, config)
    prompt = torch.tensor([[0, 2]])

    # The exact probability of all 64 possible three-token continuations.
    outcomes = torch.tensor(list(itertools.product(range(4), repeat=3)))

    def exact(model, temperature):
        with torch.no_grad():
            logits = model(torch.cat([prompt.expand(64, 2), outcomes], dim=1))
        log_p = (logits / temperature).log_softmax(-1)
        return log_p[:, 1:4].gather(2, outcomes[..., None]).sum(dim=(1, 2)).exp()

    generator = torch.Generator().manual_seed(0)
    counts = torch.zeros(64)
    for _ in range(3000):
        if method == "plain":
            result = generate(target, prompt, 3, temperature, generator=generator)
        else:
            result = speculative_generate(target, draft, prompt, 3, 2, temperature, generator)
        a, b, c = result.tokens
        counts[16 * a + 4 * b + c] += 1

    limit = 115  # beyond the 99.99th percentile for 63 degrees of freedom
    assert chi_square(counts, exact(target, temperature)) < limit
    # The test has teeth: the draft's distribution and a wrong temperature fail it.
    assert chi_square(counts, exact(draft, temperature)) > 2 * limit
    assert chi_square(counts, exact(target, 1.6 - temperature)) > 2 * limit


# --- the paper's formulas ----------------------------------------------------


@pytest.mark.parametrize(
    "alpha, gamma, speed", [(0.6, 2, 1.96), (0.7, 3, 2.53), (0.8, 5, 3.69), (0.9, 10, 6.86)]
)
def test_tokens_per_run_matches_table_1(alpha, gamma, speed):
    assert expected_tokens_per_run(alpha, gamma) == pytest.approx(speed, abs=0.006)


@pytest.mark.parametrize(
    "alpha, gamma, c, speed", [(0.75, 7, 0.02, 3.2), (0.82, 7, 0.11, 2.5), (0.53, 5, 0.02, 1.9)]
)
def test_speedup_matches_table_4(alpha, gamma, c, speed):
    assert expected_speedup(alpha, gamma, c) == pytest.approx(speed, abs=0.06)


def test_tokens_per_run_when_everything_is_accepted():
    assert expected_tokens_per_run(1.0, 4) == 5


def test_best_gamma_is_zero_when_the_draft_costs_more_than_it_helps():
    assert best_gamma(alpha=0.3, c=0.5) == 0
    assert best_gamma(alpha=0.9, c=0.02) > 5
