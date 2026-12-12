import jax
import jax.numpy as jnp

tree_map = jax.tree_util.tree_map

# AdamW written by hand instead of using optax. same idea as in tiny-gpt-numpy,
# just working on a whole dict of weights at once with tree_map


def adamw_init(params):
    return {
        "m": tree_map(jnp.zeros_like, params),  # running average of the gradient (momentum)
        "v": tree_map(jnp.zeros_like, params),  # running average of gradient^2 (how noisy)
        "t": jnp.zeros((), jnp.int32),
    }


def adamw_update(params, grads, state, lr, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.1):
    t = state["t"] + 1
    m = tree_map(lambda m, g: b1 * m + (1 - b1) * g, state["m"], grads)
    v = tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, state["v"], grads)

    # bias correction, m and v start at zero so they're too small at the beginning
    m_fix = 1 - b1 ** t
    v_fix = 1 - b2 ** t

    def update(p, m, v):
        step = (m / m_fix) / (jnp.sqrt(v / v_fix) + eps)
        if p.ndim >= 2:  # weight decay only on matrices, not on the norm weights
            step = step + weight_decay * p
        return p - lr * step

    new_params = tree_map(update, params, m, v)
    return new_params, {"m": m, "v": v, "t": t}


def clip_grads(grads, max_norm=1.0):
    norm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)))
    scale = jnp.minimum(1.0, max_norm / (norm + 1e-6))
    return tree_map(lambda g: g * scale, grads), norm


def lr_schedule(step, max_lr, warmup, total_steps):
    # ramp up for `warmup` steps, then cosine down to 10% of max
    warm = max_lr * (step + 1) / warmup
    progress = jnp.clip((step - warmup) / max(1, total_steps - warmup), 0.0, 1.0)
    decay = max_lr * (0.1 + 0.9 * 0.5 * (1 + jnp.cos(jnp.pi * progress)))
    return jnp.where(step < warmup, warm, decay)
