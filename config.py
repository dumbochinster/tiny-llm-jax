from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 32768
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    seq_len: int = 1024
    # remat = don't keep every activation in memory, recompute them in the backward pass.
    # a bit slower but lets bigger models fit on the TPU
    remat: bool = True
    # what the math runs in. train.py picks this based on the hardware (see --precision)
    compute_dtype: str = "bfloat16"

    @property
    def head_dim(self):
        return self.dim // self.n_heads

    @property
    def ffn_hidden(self):
        # swiglu has 3 weight matrices instead of 2, so we use 8/3 * dim instead of 4 * dim
        # to keep the parameter count about the same. rounded up to a multiple of 128 (TPUs like that)
        hidden = int(8 * self.dim / 3)
        return 128 * ((hidden + 127) // 128)


PRESETS = {
    # for testing on a laptop
    "tiny": ModelConfig(dim=256, n_layers=4, n_heads=4, seq_len=256),
    # ~60M params, sized for kaggle's free T4 GPUs
    "mini": ModelConfig(dim=512, n_layers=8, n_heads=8, seq_len=512),
    # about GPT-2 small size, ~135M params
    "small": ModelConfig(dim=768, n_layers=12, n_heads=12, seq_len=1024),
    # ~220M params, same shape as the model in the video
    "base": ModelConfig(dim=1024, n_layers=12, n_heads=16, seq_len=1024),
}
