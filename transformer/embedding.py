"""Token embeddings and sinusoidal positional encoding (sections 3.4 and 3.5)."""

import math

import torch
import torch.nn as nn

from .config import PAD_ID


class PositionalEncoding(nn.Module):
    """
    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    Precomputed once and stored as a buffer (moves to the GPU with the model,
    but isn't a trainable parameter).
    """

    def __init__(self, d_model, max_len):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)                      # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x):
        n = x.size(1)
        if n > self.pe.size(1):
            raise ValueError(f"sequence length {n} is longer than max_len {self.pe.size(1)}")
        return x + self.pe[:, :n]


class Embeddings(nn.Module):
    """
    token ids -> embedding * sqrt(d_model) + positional encoding -> dropout

    One instance is shared by the encoder and decoder, and its weight matrix
    is also used as the output projection (weight tying, section 3.4). This
    works because prepare_data.py built one shared English+Hindi vocabulary.
    """

    def __init__(self, vocab_size, d_model, max_len, dropout):
        super().__init__()
        self.d_model = d_model
        self.token = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.position = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens):
        # "we multiply those weights by sqrt(d_model)"  (section 3.4)
        x = self.token(tokens) * math.sqrt(self.d_model)
        return self.dropout(self.position(x))
