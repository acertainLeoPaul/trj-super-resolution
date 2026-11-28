"""A small residual super-resolution network.

Deliberately tiny: the point is comparing training objectives, not chasing PSNR.
Two variants share the same capacity so the loss is the only difference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(x)))


class SRNet(nn.Module):
    """Predicts a residual correction on a bicubic upsample."""

    def __init__(self, scale=2, channels=3, width=48, blocks=6):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(channels, width, 3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(width) for _ in range(blocks)])
        self.tail = nn.Conv2d(width, channels * scale * scale, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x):
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        h = self.head(x)
        h = self.body(h)
        h = self.tail(h)
        h = F.pixel_shuffle(h, self.scale)
        return base + h


def count_params(m) -> int:
    return sum(p.numel() for p in m.parameters())
