"""Trajectory encoder (Section 3.3): input units, hierarchical attention, global layers and three task heads."""
from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EncoderConfig
from .trajectory import Series

NEG_INF = float("-inf")


def sinusoidal(values: torch.Tensor, width: int, scale: float) -> torch.Tensor:
    """Sinusoidal encoding of a real-valued offset (time in s or distance in m)."""
    half = width // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=values.device, dtype=values.dtype) / half)
    arg = (values / scale).unsqueeze(-1) * freq
    return torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1)


class LocalAttention(nn.Module):
    """One multi-head attention layer in which second k attends to the seconds within ``span`` of it."""

    def __init__(self, width: int, n_heads: int, span: int, dropout: float):
        super().__init__()
        assert width % n_heads == 0
        self.width, self.n_heads, self.span = width, n_heads, span
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, e: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        b, k, d = e.shape
        h, s = self.n_heads, self.span
        win = 2 * s + 1
        q = self.query(e).view(b, k, h, d // h)

        def windows(z):                                    # (b, k, d) -> (b, k, win, d)
            z = F.pad(z, (0, 0, s, s))
            return z.unfold(1, win, 1).permute(0, 1, 3, 2)

        keys = windows(self.key(e)).reshape(b, k, win, h, d // h)
        vals = windows(self.value(e)).reshape(b, k, win, h, d // h)
        ok = F.pad(valid, (s, s), value=False).unfold(1, win, 1)          # (b, k, win)
        att = torch.einsum("bkhd,bkwhd->bkhw", q, keys) / math.sqrt(d // h)
        att = att.masked_fill(~ok.unsqueeze(2), NEG_INF)
        att = torch.softmax(att, dim=-1)
        att = torch.nan_to_num(att, nan=0.0)               # rows of padding have no valid key
        att = self.drop(att)
        mixed = torch.einsum("bkhw,bkwhd->bkhd", att, vals).reshape(b, k, d)
        return self.out(mixed)


class TrajectoryEncoder(nn.Module):
    """Multi-task Transformer with hierarchical attention.

    ``forward`` returns the three scores of Eq. (5) for every second of every series in the batch.
    """

    def __init__(self, cfg: EncoderConfig = EncoderConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.embed = nn.Linear(3, d)                                   # e_ik
        self.unit_proj = nn.Linear(d, d)                               # W_u, b_u
        self.unit_vec = nn.Parameter(torch.randn(d) / math.sqrt(d))    # u
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.ff_width, cfg.dropout, batch_first=True)
        self.global_layers = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)  # F_glob
        self.local = LocalAttention(d, cfg.n_heads, cfg.local_span, cfg.dropout)
        self.queue_head = nn.Linear(2 * d, 1)                          # xi
        self.entry_head = nn.Linear(3 * d, 1)                          # eta_in
        self.exit_head = nn.Linear(3 * d, 1)                           # eta_out

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def second_stage_parameters(self):
        """The three task heads and the last global layer, which the second training stage updates."""
        mods = [self.queue_head, self.entry_head, self.exit_head, self.global_layers.layers[-1]]
        return [p for m in mods for p in m.parameters()]

    def forward(self, batch: "Batch"):
        cfg = self.cfg
        g, valid = batch.features, batch.valid                 # (b, k, 3), (b, k)
        b, k, _ = g.shape
        p = cfg.unit_len
        r = k // p
        e = self.embed(g)                                      # E_i
        # attention over the seconds of a unit, Eq. (3)
        score = torch.tanh(self.unit_proj(e)) @ self.unit_vec
        score = score.masked_fill(~valid, NEG_INF).view(b, r, p)
        unit_valid = valid.view(b, r, p).any(dim=-1)
        weight = torch.nan_to_num(torch.softmax(score, dim=-1), nan=0.0)
        z = (weight.unsqueeze(-1) * e.view(b, r, p, -1)).sum(dim=2)
        z = z + sinusoidal(batch.unit_time, cfg.width, cfg.time_encoding_scale) + sinusoidal(
            batch.unit_dist, cfg.width, cfg.dist_encoding_scale)
        h = self.global_layers(z, src_key_padding_mask=~unit_valid)     # H_i
        h_sec = h.repeat_interleave(p, dim=1)                           # h_{i, r(k)}
        e_loc = self.local(e, valid)
        xi = self.queue_head(torch.cat([h_sec, e], dim=-1)).squeeze(-1)
        both = torch.cat([h_sec, e, e_loc], dim=-1)
        eta_in = self.entry_head(both).squeeze(-1)
        eta_out = self.exit_head(both).squeeze(-1)
        xi = torch.where(batch.has, xi, torch.zeros_like(xi))           # a missing second has xi = 0
        eta_in = eta_in.masked_fill(~batch.scored, NEG_INF)             # -inf outside B_i
        eta_out = eta_out.masked_fill(~batch.scored, NEG_INF)
        return xi, eta_in, eta_out


class Batch:
    """Padded batch of series for the encoder."""

    def __init__(self, series: Sequence[Series], cfg: EncoderConfig, device=None):
        p = cfg.unit_len
        lengths = [s.n_seconds for s in series]
        k = int(math.ceil(max(lengths) / p) * p)
        b = len(series)
        feat = np.zeros((b, k, 3), dtype=np.float32)
        valid = np.zeros((b, k), dtype=bool)
        has = np.zeros((b, k), dtype=bool)
        scored = np.zeros((b, k), dtype=bool)
        ut = np.zeros((b, k // p), dtype=np.float32)
        ud = np.zeros((b, k // p), dtype=np.float32)
        for i, s in enumerate(series):
            n = s.n_seconds
            feat[i, :n] = s.features(cfg)
            valid[i, :n] = True
            has[i, :n] = s.has
            scored[i, :n] = s.scoring_set(cfg)
            t_off, x_off = s.unit_offsets(cfg)
            ut[i, :t_off.size], ud[i, :x_off.size] = t_off, x_off
        self.lengths = torch.as_tensor(lengths, device=device)
        self.features = torch.as_tensor(feat, device=device)
        self.valid = torch.as_tensor(valid, device=device)
        self.has = torch.as_tensor(has, device=device)
        self.scored = torch.as_tensor(scored, device=device)
        self.unit_time = torch.as_tensor(ut, device=device)
        self.unit_dist = torch.as_tensor(ud, device=device)


def encode(encoder: TrajectoryEncoder, series: Sequence[Series], batch_size: int = 64) -> List[tuple]:
    """Scores (xi, eta_in, eta_out) of every series as 1-D tensors of its own length (keeps the graph)."""
    out: List[tuple] = [None] * len(series)
    order = np.argsort([s.n_seconds for s in series])
    device = next(encoder.parameters()).device
    for start in range(0, len(series), batch_size):
        idx = order[start:start + batch_size]
        batch = Batch([series[i] for i in idx], encoder.cfg, device)
        xi, eta_in, eta_out = encoder(batch)
        for row, i in enumerate(idx):
            n = series[i].n_seconds
            out[i] = (xi[row, :n], eta_in[row, :n], eta_out[row, :n])
    return out
