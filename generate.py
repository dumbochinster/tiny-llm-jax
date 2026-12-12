# make one or more trained models finish a sentence.
#
#   python generate.py --ckpt checkpoints/youtube/ckpt.pkl checkpoints/wikipedia/ckpt.pkl \
#                      --prompt "Hi, my name is"

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from tokenizers import Tokenizer

from model import forward, load_checkpoint


def generate(params, cfg, tok, prompt, length=100, temperature=0.8, top_k=50, seed=0):
    eot = tok.token_to_id("<|endoftext|>")
    ids = tok.encode(prompt).ids
    key = jax.random.PRNGKey(seed)

    # always feed a full-size window (padded with zeros) so jax only compiles once.
    # the causal mask means the padding after our text can't affect anything
    fwd = jax.jit(lambda p, t: forward(p, t, cfg))
    window = np.zeros((1, cfg.seq_len), np.int32)

    for _ in range(length):
        context = ids[-cfg.seq_len:]
        window[:] = 0
        window[0, :len(context)] = context
        logits = fwd(params, window)[0, len(context) - 1] / temperature

        if top_k:
            kth_best = jnp.sort(logits)[-top_k]
            logits = jnp.where(logits < kth_best, -jnp.inf, logits)

        key, sub = jax.random.split(key)
        next_id = int(jax.random.categorical(sub, logits))
        if next_id == eot:
            break
        ids.append(next_id)

    return tok.decode(ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", nargs="+", required=True)
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--prompt", default="Hi, my name is")
    parser.add_argument("--length", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    for path in args.ckpt:
        params, cfg = load_checkpoint(path)
        text = generate(params, cfg, tok, args.prompt, args.length,
                        args.temperature, args.top_k, args.seed)
        print(f"===== {path}\n{text}\n")


if __name__ == "__main__":
    main()
