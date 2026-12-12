# streams one dataset, tokenizes it and writes the tokens to disk:
#   data/<source>/train.bin   data/<source>/val.bin
# each token is a uint16 (2 bytes), so 1B tokens = 2GB on disk.
#
#   python prepare_data.py --source youtube --tokens 1e9

import argparse
import os
import time

import numpy as np
from tokenizers import Tokenizer

from data import SOURCES, stream_texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, choices=list(SOURCES))
    parser.add_argument("--tokens", type=float, default=1e9, help="stop after this many tokens")
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--out", default="data")
    parser.add_argument("--val_every", type=int, default=200, help="every Nth document goes to val")
    parser.add_argument("--force", action="store_true", help="redo it even if it's already done")
    args = parser.parse_args()

    out_dir = os.path.join(args.out, args.source)
    done_file = os.path.join(out_dir, "done.txt")
    if os.path.exists(done_file) and not args.force:
        # handy on kaggle: re-running the notebook doesn't download everything again
        print(f"{args.source} is already prepared ({open(done_file).read().strip()}), skipping")
        return

    tok = Tokenizer.from_file(args.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    assert tok.get_vocab_size() < 2 ** 16, "vocab too big for uint16"

    os.makedirs(out_dir, exist_ok=True)
    train_f = open(os.path.join(out_dir, "train.bin"), "wb")
    val_f = open(os.path.join(out_dir, "val.bin"), "wb")

    target = int(args.tokens)
    n_docs = n_train = n_val = 0
    t0 = time.time()
    batch = []

    def flush(batch):
        nonlocal n_docs, n_train, n_val
        # encode_batch runs on all cpu cores, way faster than one by one
        for enc in tok.encode_batch(batch):
            ids = np.array(enc.ids + [eot], dtype=np.uint16)
            if n_docs % args.val_every == 0:
                val_f.write(ids.tobytes())
                n_val += len(ids)
            else:
                train_f.write(ids.tobytes())
                n_train += len(ids)
            n_docs += 1

    for text in stream_texts(args.source):
        batch.append(text)
        if len(batch) == 256:
            flush(batch)
            batch = []
            rate = n_train / (time.time() - t0)
            print(f"\r{n_train / 1e6:,.0f}M / {target / 1e6:,.0f}M tokens | "
                  f"{n_docs:,} docs | {rate / 1e3:,.0f}k tok/s", end="", flush=True)
            if n_train >= target:
                break
    if batch:
        flush(batch)

    train_f.close()
    val_f.close()
    summary = f"{n_train:,} train tokens, {n_val:,} val tokens from {n_docs:,} documents"
    with open(done_file, "w") as f:
        f.write(summary)
    print(f"\ndone: {summary}")


if __name__ == "__main__":
    main()
