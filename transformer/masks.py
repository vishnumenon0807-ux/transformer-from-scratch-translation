"""Attention masks. True means "may attend to this position"."""

import torch

from .config import PAD_ID


def make_src_mask(src):
    """(batch, src_len) -> (batch, 1, 1, src_len). True where the token is real."""
    return (src != PAD_ID)[:, None, None, :]


def make_tgt_mask(tgt):
    """
    (batch, tgt_len) -> (batch, 1, tgt_len, tgt_len).
    Position i may attend to position j only if j <= i and j is not padding.
    """
    n = tgt.size(1)
    causal = torch.tril(torch.ones(n, n, dtype=torch.bool, device=tgt.device))
    pad = (tgt != PAD_ID)[:, None, None, :]
    return pad & causal[None, None, :, :]
