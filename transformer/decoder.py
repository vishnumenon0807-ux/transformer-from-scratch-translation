"""Decoder layer and decoder stack (section 3.1)."""

import torch.nn as nn

from .attention import MultiHeadAttention
from .feed_forward import PositionwiseFeedForward


class DecoderLayer(nn.Module):
    """
    Masked self-attention, then cross-attention over the encoder output,
    then feed-forward. Each sublayer is LayerNorm(x + Dropout(Sublayer(x))).
    """

    def __init__(self, cfg):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ffn = PositionwiseFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.norm3 = nn.LayerNorm(cfg.d_model)
        self.drop1 = nn.Dropout(cfg.dropout)
        self.drop2 = nn.Dropout(cfg.dropout)
        self.drop3 = nn.Dropout(cfg.dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        # 1. masked self-attention: each target position sees only earlier ones
        x = self.norm1(x + self.drop1(self.self_attn(x, x, x, tgt_mask)))
        # 2. cross-attention: queries from the decoder, keys and values from the encoder
        x = self.norm2(x + self.drop2(self.cross_attn(x, memory, memory, src_mask)))
        # 3. feed-forward
        x = self.norm3(x + self.drop3(self.ffn(x)))
        return x


class Decoder(nn.Module):
    """N decoder layers. Takes already-embedded target input (batch, tgt_len, d_model)."""

    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.n_layers))

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x
