import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from model import GPT, GPTConfig, KVCache

TINY = GPTConfig(vocab_size=50, max_positions=32, d_model=24, n_layers=3, n_heads=4)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(TINY).eval()


@pytest.fixture
def ids():
    torch.manual_seed(1)
    return torch.randint(0, TINY.vocab_size, (1, 12))


# --- the from-scratch GPT-2 -------------------------------------------------


def test_logits_match_hugging_face(ids):
    torch.manual_seed(0)
    hf = GPT2LMHeadModel(
        GPT2Config(vocab_size=50, n_positions=32, n_embd=24, n_layer=3, n_head=4)
    ).eval()
    ours = GPT.from_hf(hf)
    with torch.no_grad():
        torch.testing.assert_close(ours(ids), hf(ids).logits, atol=1e-5, rtol=1e-5)


def test_future_tokens_do_not_change_earlier_logits(model, ids):
    changed = ids.clone()
    changed[0, 8:] = (changed[0, 8:] + 1) % TINY.vocab_size
    with torch.no_grad():
        torch.testing.assert_close(model(ids)[:, :8], model(changed)[:, :8])


def test_too_many_tokens_is_an_error(model):
    with pytest.raises(ValueError, match="32"):
        model(torch.zeros(1, 33, dtype=torch.long))


# --- the KV cache -----------------------------------------------------------


@pytest.mark.parametrize("pieces", [[12], [1] * 12, [5, 1, 1, 4, 1], [1, 11]])
def test_feeding_in_pieces_matches_feeding_at_once(model, ids, pieces):
    cache = KVCache.for_model(model)
    with torch.no_grad():
        chunks = [model(part, cache) for part in ids.split(pieces, dim=1)]
        torch.testing.assert_close(torch.cat(chunks, dim=1), model(ids), atol=1e-5, rtol=1e-5)
    assert cache.length == 12


def test_rollback_leaves_no_trace_of_rejected_tokens(model, ids):
    wrong = (ids[:, 6:10] + 7) % TINY.vocab_size
    cache = KVCache.for_model(model)
    with torch.no_grad():
        model(ids[:, :6], cache)
        model(wrong, cache)
        cache.rollback(6)
        after_rollback = model(ids[:, 6:], cache)
        torch.testing.assert_close(after_rollback, model(ids)[:, 6:], atol=1e-5, rtol=1e-5)


def test_rollback_cannot_go_forward(model, ids):
    cache = KVCache.for_model(model)
    with torch.no_grad():
        model(ids[:, :4], cache)
    with pytest.raises(ValueError):
        cache.rollback(5)


def test_overfilling_the_cache_is_an_error(model, ids):
    cache = KVCache.for_model(model, max_len=10)
    with torch.no_grad(), pytest.raises(ValueError, match="10"):
        model(ids, cache)


def test_a_bigger_cache_does_not_lift_the_position_limit(model):
    cache = KVCache.for_model(model, max_len=40)
    with torch.no_grad(), pytest.raises(ValueError, match="32"):
        model(torch.zeros(1, 33, dtype=torch.long), cache)
