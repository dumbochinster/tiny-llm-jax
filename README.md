# tiny-llm-jax

Version 2 of my [tiny-gpt-numpy](https://github.com/dumbochinster/tiny-gpt-numpy).

Same idea, a GPT that guesses the next token, but now big enough to be a real (small) LLM: **~135M parameters, trained on hundreds of millions of tokens, on a free Kaggle TPU**.

The experiment: train **3 identical models** on 3 different kinds of text and see how much the data changes them.

| model | trained on |
|---|---|
| youtube | ~1.1M YouTube video transcripts (all Creative Commons licensed) |
| wikipedia | English Wikipedia |
| stackexchange | Stack Overflow + the other Stack Exchange sites |
| mixed (bonus) | all of the above + public domain books + arxiv papers + common crawl |

Then ask them all the same question and put them through some multiple choice benchmarks.

## What changed from v1

v1 was pure NumPy on a laptop CPU. That's great for learning the math but way too slow for real data, the YouTube data alone would take years. So:

| | v1 (numpy) | v2 (this) | why |
|---|---|---|---|
| framework | NumPy | JAX | runs on TPUs, which is what Kaggle gives you for free |
| backward pass | written by hand | `jax.grad` | I already did it by hand once. this is the ONLY thing I let JAX do for me |
| tokenizer | 1 character = 1 token | BPE, 32k tokens | words become 1-2 tokens instead of 5-10 letters, so the model sees way more text per step |
| positions | learned position embedding | **RoPE** | rotates q and k by an angle based on position, so attention cares about *distance* between tokens. works better on long text |
| normalization | LayerNorm | **RMSNorm** | simpler (no mean, no bias), same job, faster |
| feed forward | ReLU | **SwiGLU** | adds a "gate" that decides what gets through. just works better, nobody's 100% sure why |
| precision | float32 | **bfloat16** (TPU) or **float16 + loss scaling** (GPU) | 16 bit math is ~2x faster and half the memory. fp16 has a small range so tiny gradients turn into 0, loss scaling fixes that |
| hardware | 1 CPU | **8 TPU cores** or **2 GPUs** | each device gets a slice of the batch, gradients get averaged (data parallel) |
| data | 1MB of Shakespeare | billions of tokens available | |

No flax, no optax, no pre-built layers. Every layer and the AdamW optimizer are written out in [model.py](model.py) and [optim.py](optim.py).

**About flash attention:** the usual flash attention kernels are written for NVIDIA GPUs (CUDA / Triton) and don't run on TPUs. On a TPU the XLA compiler already fuses the attention math, and with 1024 tokens of context plain attention fits in memory fine (with `remat`, see [config.py](config.py)). So I skipped it.

## How it works, step by step

```
1. train_tokenizer.py   learn a 32k token BPE vocab from a sample of all 3 datasets
2. prepare_data.py      stream a dataset from huggingface, turn it into tokens, save as data/<name>/train.bin
3. train.py             train a model on one (or several mixed) datasets
4. generate.py          make the models finish a sentence
5. evaluate.py          multiple choice benchmarks
```

**Training** is the same loop as v1: take a chunk of tokens, the target is the same chunk shifted by one, measure how wrong the guesses were (cross entropy), compute gradients, nudge the weights with AdamW, repeat. The learning rate warms up for 500 steps and then follows a cosine curve down.

**Benchmarks**: a 135M model can't really answer "what is 2+2". So instead of asking, for every answer option we measure how likely the model thinks it is as a continuation of the question, and pick the most likely one. This is how small models are normally evaluated.

| benchmark | what it tests |
|---|---|
| SciQ | science exam questions |
| ARC-Easy | grade school science |
| HellaSwag | common sense, "what happens next" |

Random guessing = 25% on all three.

## Running it on Kaggle (free TPU)

1. New notebook → File → Import notebook → upload [kaggle_tpu.ipynb](kaggle_tpu.ipynb)
2. Settings on the right: **Accelerator = TPU**, **Internet = On**
3. Run all cells

The notebook does everything: tokenizer, data, 3 training runs, comparison, benchmarks. Change `TOKENS` at the top to train longer or shorter. Training prints its speed and an ETA so you know if it fits in the session.

### No TPU? Use Kaggle's free GPUs instead

Same steps with [kaggle_gpu.ipynb](kaggle_gpu.ipynb) and **Accelerator = GPU T4 x2**. T4s are much slower than a TPU, so it uses the `mini` model (~60M params, 512 tokens of context) and fewer tokens. Precision is picked automatically: bf16 on TPU, fp16 with loss scaling on GPU (T4s can't do bf16 fast).

## Running it locally (tiny version, just to see it work)

```
pip install -r requirements.txt
python train_tokenizer.py --chars 2e6 --vocab_size 4096
python prepare_data.py --source youtube --tokens 2e6
python train.py --data youtube --preset tiny --tokens 2e6 --batch_size 8
python generate.py --ckpt checkpoints/run/ckpt.pkl
```

## Results

*(training in progress, will fill this in)*

| model | SciQ | ARC-Easy | HellaSwag |
|---|---|---|---|
| youtube | - | - | - |
| wikipedia | - | - | - |
| stackexchange | - | - | - |
| mixed | - | - | - |

## Files

```
config.py           model sizes (tiny / mini / small / base)
model.py            the transformer: RMSNorm, RoPE, attention, SwiGLU, loss
optim.py            AdamW, gradient clipping, lr schedule, fp16 loss scaling
data.py             where every dataset comes from + the batch loader
train_tokenizer.py  BPE tokenizer
prepare_data.py     dataset -> tokens on disk
train.py            training loop, multi-core, checkpoints, resume
generate.py         text generation (compare several models at once)
evaluate.py         SciQ / ARC-Easy / HellaSwag
kaggle_tpu.ipynb    the whole thing as a kaggle notebook (TPU)
kaggle_gpu.ipynb    same thing for kaggle's free T4 GPUs
```

## Credits

- Inspired by Green Code's YouTube series on building an LLM from scratch
- Data: [Common Pile](https://huggingface.co/common-pile) (openly licensed text) and [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia)
- RoPE: Su et al. 2021, SwiGLU: Shazeer 2020, RMSNorm: Zhang & Sennrich 2019
- Andrej Karpathy's nanoGPT and llm.c for a lot of the training setup ideas
