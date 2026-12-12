import math
import pickle

import jax
import jax.numpy as jnp

from config import ModelConfig

# the whole model is just a nested dict of arrays + the functions below.
# jax only does one thing for us: jax.grad works out the backward pass automatically.
# (in tiny-gpt-numpy I wrote every backward pass by hand, once was enough)


def init_params(cfg, key):
    keys = iter(jax.random.split(key, 2 + 7 * cfg.n_layers))

    def normal(shape, std=0.02):
        return jax.random.normal(next(keys), shape, jnp.float32) * std

    # layers that add into the residual stream start extra small, so the
    # model starts out close to "do nothing" (same trick GPT-2 uses)
    out_std = 0.02 / math.sqrt(2 * cfg.n_layers)
    dim, hidden = cfg.dim, cfg.ffn_hidden

    blocks = []
    for _ in range(cfg.n_layers):
        blocks.append({
            "norm1": jnp.ones(dim),
            "wq": normal((dim, dim)),
            "wk": normal((dim, dim)),
            "wv": normal((dim, dim)),
            "wo": normal((dim, dim), out_std),
            "norm2": jnp.ones(dim),
            "w_gate": normal((dim, hidden)),
            "w_up": normal((dim, hidden)),
            "w_down": normal((hidden, dim), out_std),
        })

    return {
        "tok_emb": normal((cfg.vocab_size, dim)),
        "blocks": blocks,
        "norm_f": jnp.ones(dim),
        "head": normal((dim, cfg.vocab_size)),
    }


def count_params(params):
    return sum(x.size for x in jax.tree_util.tree_leaves(params))


def rms_norm(x, weight, eps=1e-6):
    # like layernorm but simpler: no mean subtraction, no bias. just divide by the
    # root-mean-square. does the same job and it's faster
    x32 = x.astype(jnp.float32)
    x32 = x32 * jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return (x32 * weight).astype(x.dtype)


def rope_tables(seq_len, head_dim, base=10000.0):
    freqs = 1.0 / (base ** (jnp.arange(0, head_dim, 2) / head_dim))
    angles = jnp.arange(seq_len)[:, None] * freqs[None, :]  # (T, head_dim/2)
    return jnp.cos(angles), jnp.sin(angles)


def apply_rope(x, cos, sin):
    # RoPE: instead of adding a "position vector", rotate pairs of numbers in q and k
    # by an angle that depends on the position. when q and k get dotted together only the
    # DIFFERENCE in angle survives, so attention ends up caring about "how far apart"
    # two tokens are, not where exactly they are
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    rotated = jnp.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return rotated.reshape(x.shape).astype(x.dtype)


def attention(x, p, n_heads, cos, sin):
    B, T, C = x.shape
    D = C // n_heads

    q = (x @ p["wq"]).reshape(B, T, n_heads, D)
    k = (x @ p["wk"]).reshape(B, T, n_heads, D)
    v = (x @ p["wv"]).reshape(B, T, n_heads, D)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

    scores = jnp.einsum("bthd,bshd->bhts", q, k) / math.sqrt(D)
    scores = scores.astype(jnp.float32)  # softmax in float32, bf16 is too rough for it

    # causal mask, no looking at future tokens
    mask = jnp.tril(jnp.ones((T, T), dtype=bool))
    scores = jnp.where(mask, scores, -1e9)
    att = jax.nn.softmax(scores, axis=-1).astype(x.dtype)

    out = jnp.einsum("bhts,bshd->bthd", att, v).reshape(B, T, C)
    return out @ p["wo"]


def swiglu(x, p):
    # old FFN:  relu(x @ W1) @ W2
    # swiglu:   (silu(x @ W_gate) * (x @ W_up)) @ W_down
    # the gate decides how much of each hidden unit gets through.
    # nobody fully knows why it works better, but it does
    gate = x @ p["w_gate"]
    gate = gate * jax.nn.sigmoid(gate)  # silu
    return (gate * (x @ p["w_up"])) @ p["w_down"]


def block(x, p, n_heads, cos, sin):
    x = x + attention(rms_norm(x, p["norm1"]), p, n_heads, cos, sin)
    x = x + swiglu(rms_norm(x, p["norm2"]), p)
    return x


def forward(params, tokens, cfg):
    # mixed precision: master weights stay float32, but the math runs in 16 bit
    # (bfloat16 on TPU, float16 on GPU). roughly 2x faster and half the memory
    dtype = jnp.dtype(cfg.compute_dtype)
    p = jax.tree_util.tree_map(lambda w: w.astype(dtype), params)

    T = tokens.shape[1]
    cos, sin = rope_tables(T, cfg.head_dim)

    def run_block(x, bp):
        return block(x, bp, cfg.n_heads, cos, sin)

    if cfg.remat:
        run_block = jax.checkpoint(run_block)

    x = p["tok_emb"][tokens]
    for bp in p["blocks"]:
        x = run_block(x, bp)
    x = rms_norm(x, p["norm_f"])
    return (x @ p["head"]).astype(jnp.float32)  # (B, T, vocab)


def loss_fn(params, x, y, cfg):
    logits = forward(params, x, cfg)
    logp = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(logp, y[..., None], axis=-1)
    return nll.mean()


def load_checkpoint(path):
    with open(path, "rb") as f:
        ckpt = pickle.load(f)
    cfg = ModelConfig(**ckpt["config"])
    params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
    return params, cfg
