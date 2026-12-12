# trains a BPE tokenizer on a bit of every dataset.
#
# BPE in one line: start with single bytes, find the pair that shows up the most
# (like "t" + "h"), glue it into a new token "th", repeat until you have 32k tokens.
# common words end up as one token, rare words get split into pieces.
#
# I wrote BPE by hand before and it was way too slow for gigabytes of text in python,
# so the actual merging here is done by huggingface's `tokenizers` (written in rust).
#
# all models use the SAME tokenizer so they can be compared fairly.

import argparse
import os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from data import stream_texts


def sample(sources, chars_per_source):
    for source in sources:
        seen = 0
        for text in stream_texts(source):
            yield text
            seen += len(text)
            if seen >= chars_per_source:
                break
        print(f"  got {seen:,} characters from {source}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default="youtube,wikipedia,stackexchange")
    parser.add_argument("--chars", type=float, default=50e6, help="characters to sample per source")
    parser.add_argument("--vocab_size", type=int, default=32768)
    parser.add_argument("--out", default="tokenizer.json")
    parser.add_argument("--force", action="store_true", help="retrain even if the file exists")
    args = parser.parse_args()

    if os.path.exists(args.out) and not args.force:
        print(f"{args.out} already exists, skipping (use --force to retrain)")
        return

    tok = Tokenizer(models.BPE())
    # byte level = any text works, even emojis or weird unicode. nothing is ever "unknown"
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=["<|endoftext|>"],  # goes between documents
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
    )

    print("sampling text and training tokenizer...")
    tok.train_from_iterator(sample(args.sources.split(","), int(args.chars)), trainer=trainer)
    tok.save(args.out)

    example = "Hi, my name is Sam and I like watching YouTube videos."
    print(f"saved {args.out} ({tok.get_vocab_size()} tokens)")
    pieces = [tok.decode([i]) for i in tok.encode(example).ids]
    print(example)
    print("->", pieces)


if __name__ == "__main__":
    main()
