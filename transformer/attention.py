"""Scaled dot-product attention and multi-head attention (section 3.2)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V      (equation 1)

    q: (batch, heads, len_q, d_k)
    k: (batch, heads, len_k, d_k)
    v: (batch, heads, len_k, d_k)
    mask: broadcastable to (batch, heads, len_q, len_k); True = may attend
    returns output (batch, heads, len_q, d_k) and weights (batch, heads, len_q, len_k)
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)

    if mask is not None:
        # Use the most negative finite number instead of -inf. With -inf, a
        # row where everything is masked gives NaN after softmax, and fp16
        # training makes that more likely to bite.
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

    weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)      (section 3.2.2)

    All heads are computed at once: one big projection to d_model, then the
    last dimension is split into n_heads pieces of size d_k.
    """

    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.last_weights = None  # kept for visualising attention later

    def _split_heads(self, x):
        # (batch, len, d_model) -> (batch, heads, len, d_k)
        b, n, _ = x.shape
        return x.view(b, n, self.n_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x):
        # (batch, heads, len, d_k) -> (batch, len, d_model)
        b, _, n, _ = x.shape
        return x.transpose(1, 2).contiguous().view(b, n, self.n_heads * self.d_k)

    def forward(self, query, key, value, mask=None):
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))
        out, weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        self.last_weights = weights.detach()
        return self.w_o(self._merge_heads(out))
