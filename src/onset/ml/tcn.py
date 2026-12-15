"""Temporal convolutional network over a rep's landmark sequence."""

from __future__ import annotations

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, ch: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(ch), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.act(x + self.net(x))
        return out


class TCN(nn.Module):
    """Dilations 1-2-4-8 give a receptive field covering the whole 48-step rep."""

    def __init__(self, in_ch: int = 26, ch: int = 64, n_cls: int = 5, dropout: float = 0.2,
                 vel: bool = True) -> None:
        super().__init__()
        self.vel = vel  # also feed frame-to-frame velocity (computed in-graph, so it exports)
        self.inp = nn.Sequential(nn.Conv1d(in_ch * (2 if vel else 1), ch, 1), nn.BatchNorm1d(ch), nn.GELU())
        self.blocks = nn.Sequential(*[Block(ch, d, dropout) for d in (1, 2, 4, 8)])
        self.head = nn.Linear(ch, n_cls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.vel:
            v = torch.cat([x[:, :, 1:2] - x[:, :, 0:1], x[:, :, 1:] - x[:, :, :-1]], dim=2) * 10.0
            x = torch.cat([x, v], dim=1)
        h = self.blocks(self.inp(x)).mean(dim=2)
        out: torch.Tensor = self.head(h)
        return out
