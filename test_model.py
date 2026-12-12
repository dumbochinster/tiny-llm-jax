# quick sanity checks, run with: python test_model.py  (or pytest)

import jax
import jax.numpy as jnp
import numpy as np

from config import ModelConfig
from model import apply_rope, forward, init_params, rope_tables
from optim import all_finite, scaler_init, scaler_update

cfg = ModelConfig(vocab_size=100, dim=64, n_layers=2, n_heads=4, seq_len=16, remat=False)
params = init_params(cfg, jax.random.PRNGKey(0))


def test_output_shape():
    tokens = jnp.zeros((2, 16), jnp.int32)
    assert forward(params, tokens, cfg).shape == (2, 16, 100)


def test_no_peeking_at_the_future():
    # changing the last token must not change predictions for any earlier position
    a = np.random.randint(0, 100, size=(1, 16))
    b = a.copy()
    b[0, -1] = (b[0, -1] + 1) % 100
    la, lb = forward(params, jnp.array(a), cfg), forward(params, jnp.array(b), cfg)
    assert np.allclose(la[0, :-1], lb[0, :-1])
    assert not np.allclose(la[0, -1], lb[0, -1])


def test_rope_only_cares_about_distance():
    # q at position 3 vs k at position 1 should score the same as q at 10 vs k at 8
    cos, sin = rope_tables(16, 8)
    q = jax.random.normal(jax.random.PRNGKey(1), (8,))
    k = jax.random.normal(jax.random.PRNGKey(2), (8,))
    # put the same q and k at every position: shape (1, T, 1, D)
    q_all = apply_rope(jnp.tile(q, (1, 16, 1, 1)), cos, sin)[0, :, 0]
    k_all = apply_rope(jnp.tile(k, (1, 16, 1, 1)), cos, sin)[0, :, 0]
    assert np.isclose(q_all[3] @ k_all[1], q_all[10] @ k_all[8], atol=1e-5)


def test_loss_scaler():
    s = scaler_init(1024.0)
    # overflow -> halve the scale and start counting again
    bad = {"w": jnp.array([1.0, jnp.inf])}
    s = scaler_update(s, all_finite(bad))
    assert float(s["scale"]) == 512.0 and int(s["good_steps"]) == 0
    # enough good steps in a row -> double it
    good = {"w": jnp.array([1.0, 2.0])}
    for _ in range(3):
        s = scaler_update(s, all_finite(good), grow_every=3)
    assert float(s["scale"]) == 1024.0


if __name__ == "__main__":
    test_output_shape()
    test_no_peeking_at_the_future()
    test_rope_only_cares_about_distance()
    test_loss_scaler()
    print("all good")
