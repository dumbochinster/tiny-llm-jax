import os

import numpy as np

# all openly licensed text. most of it comes from the Common Pile
# (https://huggingface.co/common-pile), wikipedia from the official cleaned dump
SOURCES = {
    "youtube": ("common-pile/youtube_filtered", None),          # ~1.1M CC-BY video transcripts
    "wikipedia": ("wikimedia/wikipedia", "20231101.en"),
    "stackexchange": ("common-pile/stackexchange_filtered", None),
    # extras for the "everything mixed" model
    "books": ("common-pile/project_gutenberg_filtered", None),
    "arxiv": ("common-pile/arxiv_papers_filtered", None),
    "commoncrawl": ("common-pile/cccc_filtered", None),
}


def stream_texts(source, seed=0):
    # streaming = read it bit by bit from huggingface instead of downloading 100s of GB first
    from datasets import load_dataset

    name, config = SOURCES[source]
    ds = load_dataset(name, config, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    for row in ds:
        text = row["text"]
        if text and text.strip():
            yield text


class BinLoader:
    # reads token files made by prepare_data.py and hands out random chunks.
    # give it several sources and it mixes them (bigger files get picked more often)

    def __init__(self, data_dir, sources, split, seq_len, batch_size):
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.arrays = []
        for s in sources:
            path = os.path.join(data_dir, s, f"{split}.bin")
            self.arrays.append(np.memmap(path, dtype=np.uint16, mode="r"))
        sizes = np.array([len(a) for a in self.arrays], dtype=np.float64)
        self.weights = sizes / sizes.sum()

    def total_tokens(self):
        return sum(len(a) for a in self.arrays)

    def next_batch(self):
        picks = np.random.choice(len(self.arrays), size=self.batch_size, p=self.weights)
        x = np.empty((self.batch_size, self.seq_len), np.int32)
        y = np.empty((self.batch_size, self.seq_len), np.int32)
        for row, which in enumerate(picks):
            data = self.arrays[which]
            i = np.random.randint(0, len(data) - self.seq_len - 1)
            chunk = data[i:i + self.seq_len + 1].astype(np.int32)
            x[row], y[row] = chunk[:-1], chunk[1:]  # target = input shifted by one
        return x, y
