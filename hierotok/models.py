"""Unimodal and multimodal Transformer architectures for Earlier Egyptian POS and MT.

Requires ``torch`` (install via ``pip install -e ".[experiments]"``).
"""

from __future__ import annotations

import torch
import torch.nn as nn

PAD, BOS, EOS, UNK = 0, 1, 2, 3


class SubwordTagger(nn.Module):
    """2-layer subword Transformer POS tagger with optional modality embeddings.

    Word representations are formed by mean-pooling contextualized subword states
    belonging to each word (transliteration pieces, hieroglyph pieces, or both).
    """

    def __init__(
        self,
        n_pieces: int,
        n_tags: int,
        d: int = 128,
        layers: int = 2,
        heads: int = 4,
        max_len: int = 1024,
        dropout: float = 0.1,
        n_modalities: int = 1,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_pieces, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        self.mod = nn.Embedding(n_modalities, d) if n_modalities > 1 else None
        layer = nn.TransformerEncoderLayer(
            d, heads, 2 * d, dropout, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d, n_tags)

    def forward(
        self,
        ids: torch.Tensor,
        word_idx: torch.Tensor,
        n_words: int,
        mod_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask = ids == 0
        h = self.emb(ids) + self.pos(torch.arange(ids.size(1), device=ids.device))[None]
        if self.mod is not None and mod_ids is not None:
            h = h + self.mod(mod_ids)
        h = self.enc(self.drop(h), src_key_padding_mask=mask)
        B, _, D = h.shape
        idx = word_idx.clamp(min=0)
        w = (~mask).float().unsqueeze(-1)
        summed = torch.zeros(B, n_words, D, device=h.device).scatter_add_(
            1, idx.unsqueeze(-1).expand(-1, -1, D), h * w
        )
        count = torch.zeros(B, n_words, 1, device=h.device).scatter_add_(
            1, idx.unsqueeze(-1), w
        )
        return self.out(summed / count.clamp(min=1))


class Seq2Seq(nn.Module):
    """3-layer Pre-LN Transformer encoder-decoder for Earlier Egyptian -> German MT."""

    def __init__(
        self,
        n_src: int,
        n_tgt: int,
        d: int = 256,
        layers: int = 3,
        heads: int = 4,
        dropout: float = 0.3,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.src_emb = nn.Embedding(n_src, d, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(n_tgt, d, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d)
        self.tf = nn.Transformer(
            d, heads, layers, layers, 2 * d, dropout, batch_first=True, norm_first=True
        )
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d, n_tgt)
        self.scale = d ** 0.5
        for emb in (self.src_emb, self.tgt_emb, self.pos):
            nn.init.normal_(emb.weight, std=d ** -0.5)
        with torch.no_grad():
            self.src_emb.weight[PAD].zero_()
            self.tgt_emb.weight[PAD].zero_()
        self.out.weight = self.tgt_emb.weight

    def _embed(self, emb: nn.Embedding, ids: torch.Tensor) -> torch.Tensor:
        pos = self.pos(torch.arange(ids.size(1), device=ids.device))[None]
        return self.drop(emb(ids) * self.scale + pos)

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        return self.tf.encoder(self._embed(self.src_emb, src), src_key_padding_mask=src == PAD)

    def decode(self, memory: torch.Tensor, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        causal = torch.triu(
            torch.ones(tgt_in.size(1), tgt_in.size(1), dtype=torch.bool, device=tgt_in.device), 1
        )
        h = self.tf.decoder(
            self._embed(self.tgt_emb, tgt_in),
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_in == PAD,
            memory_key_padding_mask=src == PAD,
        )
        return self.out(h)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(src), src, tgt_in)
