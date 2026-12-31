"""GPT-2 from scratch, with a KV cache that can be rolled back.

Shapes used throughout: B = batch, T = tokens fed in now, S = slots to attend
to (the whole cache, or T without one), H = heads, D = size of one head.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    max_positions: int = 1024
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12


class KVCache:
    """Remembers every layer's keys and values so old tokens are never re-run.

    Attention for a new token needs the keys and values of all earlier tokens.
    Those never change once computed (a token cannot see the future), so they
    are stored once and reused.

    `length` is the number of valid tokens. Rolling back only lowers `length`:
    the stale entries stay in memory and get overwritten by the next tokens.
    Speculative decoding depends on this being free, because it throws away
    the rejected guesses after every round.

    The cache has a fixed size, and attention always sees all of it, with the
    unused and stale slots masked out. Attending only to the filled part would
    be less work, but then every step has a new tensor size, and Apple's GPU
    compiles code for each new size. Fixed-size steps were up to 20% faster.
    """

    def __init__(self, config: GPTConfig, max_len: int, batch_size: int, device, dtype):
        head_dim = config.d_model // config.n_heads
        shape = (config.n_layers, batch_size, config.n_heads, max_len, head_dim)
        self.keys = torch.zeros(shape, device=device, dtype=dtype)
        self.values = torch.zeros(shape, device=device, dtype=dtype)
        self.max_len = max_len
        self.length = 0

    @classmethod
    def for_model(cls, model: "GPT", max_len: int | None = None, batch_size: int = 1):
        weight = model.token_emb.weight
        max_len = max_len or model.config.max_positions
        return cls(model.config, max_len, batch_size, weight.device, weight.dtype)

    def store(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        """Write new keys/values after the valid ones; return the whole cache."""
        end = self.length + k.shape[2]
        self.keys[layer, :, :, self.length:end] = k
        self.values[layer, :, :, self.length:end] = v
        return self.keys[layer], self.values[layer]

    def rollback(self, length: int) -> None:
        if not 0 <= length <= self.length:
            raise ValueError(f"cannot roll back from {self.length} to {length} tokens")
        self.length = length


class Attention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)

    def forward(self, x, mask, cache: KVCache | None, layer: int):
        B, T, C = x.shape
        q, k, v = (
            part.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)  # B H T D
            for part in self.qkv(x).chunk(3, dim=-1)
        )
        if cache is not None:
            k, v = cache.store(layer, k, v)  # B H S D

        # How much each new token (T) looks at every slot (S).
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])  # B H T S
        weights = scores.masked_fill(mask, float("-inf")).softmax(dim=-1)
        return self.out((weights @ v).transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attn = Attention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.mlp_in = nn.Linear(config.d_model, 4 * config.d_model)
        self.mlp_out = nn.Linear(4 * config.d_model, config.d_model)

    def forward(self, x, mask, cache, layer):
        x = x + self.attn(self.norm1(x), mask, cache, layer)
        return x + self.mlp_out(F.gelu(self.mlp_in(self.norm2(x)), approximate="tanh"))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_positions, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, ids: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        """Next-token logits after every token in `ids` (B, T, vocab).

        With a cache, `ids` holds only the tokens the cache has not seen yet.
        """
        T = ids.shape[1]
        start = cache.length if cache is not None else 0
        limit = self.config.max_positions
        if cache is not None:
            limit = min(limit, cache.max_len)
        if start + T > limit:
            raise ValueError(f"{start + T} tokens do not fit in {limit} positions")

        positions = torch.arange(start, start + T, device=ids.device)
        x = self.token_emb(ids) + self.pos_emb(positions)

        # True = hidden. A token may look at every position up to and including
        # its own, which also hides the unused and stale slots of the cache.
        slots = torch.arange(cache.max_len if cache is not None else T, device=ids.device)
        mask = slots > positions[:, None]
        for layer, block in enumerate(self.blocks):
            x = block(x, mask, cache, layer)
        if cache is not None:
            cache.length = start + T
        # GPT-2 reuses the token embedding as its output layer.
        return F.linear(self.norm(x), self.token_emb.weight)

    @property
    def device(self):
        return self.token_emb.weight.device

    @classmethod
    def from_hf(cls, hf_model) -> "GPT":
        """Copy the weights of a Hugging Face GPT2LMHeadModel into this class."""
        c = hf_model.config
        with torch.device("meta"):  # shapes only: the real weights are attached below
            model = cls(GPTConfig(c.vocab_size, c.n_positions, c.n_embd, c.n_layer, c.n_head))
        source = hf_model.transformer.state_dict()
        weights = {
            "token_emb.weight": source["wte.weight"],
            "pos_emb.weight": source["wpe.weight"],
            "norm.weight": source["ln_f.weight"],
            "norm.bias": source["ln_f.bias"],
        }
        names = {
            "norm1": "ln_1", "attn.qkv": "attn.c_attn", "attn.out": "attn.c_proj",
            "norm2": "ln_2", "mlp_in": "mlp.c_fc", "mlp_out": "mlp.c_proj",
        }
        for i in range(c.n_layer):
            for ours, theirs in names.items():
                weight = source[f"h.{i}.{theirs}.weight"]
                # HF's Conv1D stores (in, out); nn.Linear stores (out, in).
                weights[f"blocks.{i}.{ours}.weight"] = weight if "norm" in ours else weight.T
                weights[f"blocks.{i}.{ours}.bias"] = source[f"h.{i}.{theirs}.bias"]
        model.load_state_dict(weights, assign=True)
        return model.eval()


def load_pretrained(name: str, device, dtype=torch.float32) -> GPT:
    from transformers import GPT2LMHeadModel

    return GPT.from_hf(GPT2LMHeadModel.from_pretrained(name, dtype=dtype)).to(device)
