"""The full encoder-decoder transformer."""

import torch
import torch.nn as nn

from .config import PAD_ID, TransformerConfig
from .decoder import Decoder
from .embedding import Embeddings
from .encoder import Encoder
from .masks import make_src_mask, make_tgt_mask


class Transformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = Embeddings(cfg.vocab_size, cfg.d_model, cfg.max_len, cfg.dropout)
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)

        # Output projection shares its weights with the token embedding.
        self.out_proj = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.out_proj.weight = self.embedding.token.weight

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if name.startswith("embedding."):
                continue
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif name.endswith("bias"):
                nn.init.zeros_(p)
        # Embeddings get multiplied by sqrt(d_model), so start them small
        # enough that the product has roughly unit variance.
        w = self.embedding.token.weight
        nn.init.normal_(w, mean=0.0, std=self.cfg.d_model ** -0.5)
        with torch.no_grad():
            w[PAD_ID].zero_()

    def encode(self, src):
        """src (batch, src_len) -> memory (batch, src_len, d_model), src_mask"""
        src_mask = make_src_mask(src)
        memory = self.encoder(self.embedding(src), src_mask)
        return memory, src_mask

    def decode(self, tgt, memory, src_mask):
        """tgt (batch, tgt_len) -> logits (batch, tgt_len, vocab)"""
        tgt_mask = make_tgt_mask(tgt)
        x = self.decoder(self.embedding(tgt), memory, src_mask, tgt_mask)
        return self.out_proj(x)

    def forward(self, src, tgt_in):
        """
        Teacher forcing: tgt_in is the target shifted right (starts with <s>,
        no final </s>). The logits at position i predict target token i+1.
        """
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    def num_params(self):
        # Tied weights are one tensor, so parameters() counts them once.
        return sum(p.numel() for p in self.parameters())
