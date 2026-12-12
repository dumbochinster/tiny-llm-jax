# trains a model on one or more of the prepared datasets.
#
#   python train.py --data youtube --out checkpoints/youtube
#   python train.py --data youtube,wikipedia,stackexchange --out checkpoints/mixed
#
# works on CPU, GPU or TPU. on a TPU with 8 cores every core gets 1/8 of the batch
# (data parallel) and jax averages the gradients between them for us.

import argparse
import os
import pickle
import time
from dataclasses import asdict, replace
from functools import partial

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from config import PRESETS
from data import BinLoader
from model import count_params, init_params, loss_fn
from optim import adamw_init, adamw_update, clip_grads, lr_schedule


def save_checkpoint(path, params, opt_state, step, cfg):
    state = jax.device_get({"params": params, "opt": opt_state})
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump({"step": step, "config": asdict(cfg), **state}, f)
    os.replace(tmp, path)  # so a crash mid-save doesn't kill the old checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="youtube", help="comma separated, e.g. youtube,wikipedia")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out", default="checkpoints/run")
    parser.add_argument("--preset", default="small", choices=list(PRESETS))
    parser.add_argument("--tokens", type=float, default=1e9, help="how many tokens to train on")
    parser.add_argument("--batch_size", type=int, default=64, help="sequences per step, across all cores")
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--no_remat", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = PRESETS[args.preset]
    if args.no_remat:
        cfg = replace(cfg, remat=False)

    np.random.seed(args.seed)
    sources = args.data.split(",")
    train_data = BinLoader(args.data_dir, sources, "train", cfg.seq_len, args.batch_size)
    val_data = BinLoader(args.data_dir, sources, "val", cfg.seq_len, args.batch_size)

    tokens_per_step = args.batch_size * cfg.seq_len
    total_steps = int(args.tokens // tokens_per_step)
    print(f"data: {sources}, {train_data.total_tokens() / 1e6:,.0f}M tokens on disk")
    print(f"training on {args.tokens / 1e6:,.0f}M tokens = {total_steps:,} steps "
          f"of {tokens_per_step:,} tokens")

    # --- devices ---
    devices = jax.devices()
    print(f"devices: {len(devices)} x {devices[0].platform}")
    assert args.batch_size % len(devices) == 0, "batch_size has to divide evenly across devices"
    mesh = Mesh(np.array(devices), ("data",))
    replicated = NamedSharding(mesh, P())       # every core has a full copy
    split_batch = NamedSharding(mesh, P("data"))  # every core gets a slice of the batch

    # --- model + optimizer ---
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt.pkl")
    start_step = 0
    if args.resume and os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            ckpt = pickle.load(f)
        params, opt_state, start_step = ckpt["params"], ckpt["opt"], ckpt["step"]
        print(f"resuming from step {start_step}")
    else:
        params = init_params(cfg, jax.random.PRNGKey(args.seed))
        opt_state = adamw_init(params)

    params = jax.device_put(params, replicated)
    opt_state = jax.device_put(opt_state, replicated)
    print(f"model: {args.preset}, {count_params(params) / 1e6:.1f}M parameters")

    @partial(jax.jit, donate_argnums=(0, 1),
             out_shardings=(replicated, replicated, replicated, replicated, replicated))
    def train_step(params, opt_state, x, y):
        loss, grads = jax.value_and_grad(loss_fn)(params, x, y, cfg)
        grads, grad_norm = clip_grads(grads, 1.0)
        lr = lr_schedule(opt_state["t"], args.lr, args.warmup, total_steps)
        params, opt_state = adamw_update(params, grads, opt_state, lr)
        return params, opt_state, loss, grad_norm, lr

    @jax.jit
    def eval_step(params, x, y):
        return loss_fn(params, x, y, cfg)

    def get_batch(loader):
        x, y = loader.next_batch()
        return jax.device_put(x, split_batch), jax.device_put(y, split_batch)

    if start_step >= total_steps:
        print("this run is already finished, nothing to do")
        return

    print("compiling (first step takes a minute)...")
    t0 = time.time()
    for step in range(start_step + 1, total_steps + 1):
        x, y = get_batch(train_data)
        params, opt_state, loss, grad_norm, lr = train_step(params, opt_state, x, y)

        if step % args.log_every == 0:
            loss = float(loss)  # this waits for the TPU to finish, so only do it sometimes
            dt = time.time() - t0
            tok_per_sec = args.log_every * tokens_per_step / dt
            eta_h = (total_steps - step) * tokens_per_step / tok_per_sec / 3600
            print(f"step {step:6d}/{total_steps} | loss {loss:.3f} | lr {float(lr):.2e} | "
                  f"grad norm {float(grad_norm):.2f} | {tok_per_sec / 1e3:,.0f}k tok/s | "
                  f"eta {eta_h:.1f}h", flush=True)
            t0 = time.time()

        if step % args.eval_every == 0 or step == total_steps:
            val = np.mean([float(eval_step(params, *get_batch(val_data))) for _ in range(20)])
            print(f"---- step {step} | val loss {val:.3f}", flush=True)
            t0 = time.time()

        if step % args.save_every == 0 or step == total_steps:
            save_checkpoint(ckpt_path, params, opt_state, step, cfg)
            print(f"---- saved {ckpt_path}", flush=True)
            t0 = time.time()


if __name__ == "__main__":
    main()
