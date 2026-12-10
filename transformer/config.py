"""Model settings and special token ids."""

from dataclasses import dataclass

# Must match prepare_data.py
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


@dataclass
class TransformerConfig:
    vocab_size: int = 16000
    d_model: int = 512      # size of every token vector
    n_heads: int = 8        # d_model must divide evenly by this
    d_ff: int = 2048        # hidden size of the feed-forward block
    n_layers: int = 6       # encoder layers, and the same number of decoder layers
    dropout: float = 0.1
    max_len: int = 512      # longest sequence the positional encoding covers


# The paper's base model (Table 3), about 52M parameters with a 16k vocab.
BASE = TransformerConfig()

# A quarter of the size, for quick experiments. About 10M parameters.
SMALL = TransformerConfig(d_model=256, n_heads=4, d_ff=1024, n_layers=3)
