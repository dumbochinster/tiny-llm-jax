# multiple choice benchmarks, to see which model is actually smarter.
#
# small models can't really "answer" a question, so we don't ask them to.
# instead, for every option we measure how likely the model thinks that option is
# as the continuation of the question, and pick the most likely one.
# random guessing gets 25% on all of these.
#
#   sciq       science exam questions
#   arc_easy   grade school science questions
#   hellaswag  "what happens next" common sense
#
#   python evaluate.py --ckpt checkpoints/*/ckpt.pkl

import argparse
import os
import re

import jax
import jax.numpy as jnp
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

from model import forward, load_checkpoint

MAX_OPTIONS = 5   # arc has a few questions with 5 options, pad everything to 5
MAX_LEN = 512


def load_sciq(limit):
    for r in load_dataset("allenai/sciq", split="validation").select(range(limit)):
        context = f"{r['support'].strip()}\nQuestion: {r['question']}\nAnswer:".strip()
        options = [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]]
        yield context, options, 3


def load_arc_easy(limit):
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation")
    for r in ds.select(range(min(limit, len(ds)))):
        options = r["choices"]["text"]
        answer = r["choices"]["label"].index(r["answerKey"])
        yield f"Question: {r['question']}\nAnswer:", options, answer


def clean_hellaswag(text):
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ").strip()


def load_hellaswag(limit):
    for r in load_dataset("Rowan/hellaswag", split="validation").select(range(limit)):
        context = clean_hellaswag(f"{r['activity_label']}: {r['ctx_a']} {r['ctx_b'].capitalize()}")
        options = [clean_hellaswag(e) for e in r["endings"]]
        yield context, options, int(r["label"])


BENCHMARKS = {"sciq": load_sciq, "arc_easy": load_arc_easy, "hellaswag": load_hellaswag}


def make_scorer(cfg):
    @jax.jit
    def token_logprobs(params, tokens):
        # log probability the model gave to each actual next token
        logp = jax.nn.log_softmax(forward(params, tokens, cfg), axis=-1)
        return jnp.take_along_axis(logp[:, :-1], tokens[:, 1:, None], axis=-1)[..., 0]

    return token_logprobs


def pick_answer(token_logprobs, params, tok, context, options, max_len):
    ctx_ids = tok.encode(context).ids
    batch = np.zeros((MAX_OPTIONS, max_len), np.int32)
    spans = []
    for i, option in enumerate(options):
        opt_ids = tok.encode(" " + option).ids
        ids = (ctx_ids + opt_ids)[-max_len:]  # if too long, cut from the front
        batch[i, :len(ids)] = ids
        spans.append((max(1, len(ids) - len(opt_ids)), len(ids)))

    lp = np.asarray(token_logprobs(params, batch))
    scores = []
    for i, (start, end) in enumerate(spans):
        total = lp[i, start - 1:end - 1].sum()  # position t predicts token t+1
        scores.append(total / max(1, len(options[i])))  # per character, so long answers aren't punished
    return int(np.argmax(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", nargs="+", required=True)
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--benchmarks", default="sciq,arc_easy,hellaswag")
    parser.add_argument("--limit", type=int, default=1000, help="max questions per benchmark")
    args = parser.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    names = args.benchmarks.split(",")
    questions = {name: list(BENCHMARKS[name](args.limit)) for name in names}

    results = {}
    for path in args.ckpt:
        params, cfg = load_checkpoint(path)
        scorer = make_scorer(cfg)
        max_len = min(MAX_LEN, cfg.seq_len)
        results[path] = {}
        for name in names:
            correct = sum(pick_answer(scorer, params, tok, c, o, max_len) == a for c, o, a in questions[name])
            results[path][name] = 100 * correct / len(questions[name])
            print(f"{path} | {name}: {results[path][name]:.1f}%", flush=True)

    print("\n| model | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 1) + "|")
    for path, scores in results.items():
        name = os.path.basename(os.path.dirname(path)) or path  # checkpoints/youtube/ckpt.pkl -> youtube
        print(f"| {name} | " + " | ".join(f"{scores[n]:.1f}%" for n in names) + " |")
    print("(random guessing = 25%)")


if __name__ == "__main__":
    main()
