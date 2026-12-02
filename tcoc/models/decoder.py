from __future__ import annotations

import math

import torch
from torch import nn


class SoftPositionEmbed(nn.Module):
    """Slot-Attention position embedding: Linear([x, y, 1-x, 1-y])."""

    def __init__(self, dim: int, size: int):
        super().__init__()
        lin = torch.linspace(0.0, 1.0, size)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        grid = torch.stack([xx, yy, 1 - xx, 1 - yy], dim=-1)  # [S, S, 4]
        self.register_buffer("grid", grid, persistent=False)
        self.proj = nn.Linear(4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [P, C, S, S]
        return x + self.proj(self.grid).permute(2, 0, 1).unsqueeze(0)


class SpatialBroadcastDecoder(nn.Module):
    """Maps [b; z] to a full-frame RGB layer and an alpha logit (Eq. object-decoder).

    Slot-Attention-style: broadcast to an 8x8 grid, add position embedding,
    upsample with stride-2 transposed convs to ``out_size``.
    """

    def __init__(self, in_dim: int, out_size: int = 64, broadcast: int = 8, channels: int = 64):
        super().__init__()
        n_up = math.log2(out_size / broadcast)
        assert n_up.is_integer() and n_up >= 0, "out_size must be broadcast * 2^k"
        self.broadcast = broadcast
        self.pos = SoftPositionEmbed(in_dim, broadcast)
        layers: list[nn.Module] = []
        c = in_dim
        for _ in range(int(n_up)):
            layers += [nn.ConvTranspose2d(c, channels, 5, stride=2, padding=2, output_padding=1), nn.ReLU()]
            c = channels
        layers += [nn.Conv2d(c, channels, 5, padding=2), nn.ReLU(), nn.Conv2d(channels, 4, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """latent: [P, in_dim] -> rgb [P, 3, H, W], alpha logit [P, H, W]."""
        x = latent[:, :, None, None].expand(-1, -1, self.broadcast, self.broadcast)
        out = self.net(self.pos(x))
        return out[:, :3], out[:, 3]
