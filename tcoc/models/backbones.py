"""Backbone wrappers.

Each backbone exposes ``out_dim``. Canonical backbones take ImageNet-normalized
masked crops ``[N, 3, 224, 224]``. State backbones take a CLIP-normalized frame
``[N, 3, 224, 224]`` and a binary mask ``[N, H, W]``.
"""

from __future__ import annotations

import torch
from torch import nn


class DINOv2Backbone(nn.Module):
    """DINOv2 ViT returning the normalized CLS token.

    Only the last ``trainable_blocks`` blocks and the final norm are trainable.
    """

    def __init__(self, name: str = "dinov2_vitb14", trainable_blocks: int = 2, pretrained: bool = True):
        super().__init__()
        self.model = torch.hub.load("facebookresearch/dinov2", name, pretrained=pretrained)
        for p in self.model.parameters():
            p.requires_grad_(False)
        for blk in list(self.model.blocks)[-trainable_blocks:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in self.model.norm.parameters():
            p.requires_grad_(True)
        self.out_dim = self.model.embed_dim

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)  # hub head is Identity -> x_norm_clstoken


class AlphaCLIPBackbone(nn.Module):
    """Frozen AlphaCLIP visual encoder (https://github.com/SunzeY/AlphaCLIP).

    Returns the projected image embedding. Always kept in eval mode.
    """

    ALPHA_MEAN, ALPHA_STD = 0.5, 0.26  # AlphaCLIP mask normalization

    def __init__(self, arch: str = "ViT-L/14", alpha_ckpt: str | None = None, device: str = "cpu"):
        super().__init__()
        import alpha_clip  # installed from the AlphaCLIP repo

        model, _ = alpha_clip.load(arch, alpha_vision_ckpt_pth=alpha_ckpt, device=device)
        self.visual = model.visual.float().eval()
        for p in self.visual.parameters():
            p.requires_grad_(False)
        self.out_dim = self.visual.output_dim

    def train(self, mode: bool = True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        alpha = (mask.unsqueeze(1).to(rgb.dtype) - self.ALPHA_MEAN) / self.ALPHA_STD
        return self.visual(rgb, alpha).float()


class StubCanonicalBackbone(nn.Module):
    """Tiny CNN stand-in for DINOv2, used only in tests."""

    def __init__(self, out_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 5, stride=4), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, out_dim)
        )
        self.out_dim = out_dim

    def forward(self, x):
        return self.net(x)


class StubStateBackbone(nn.Module):
    """Tiny frozen CNN stand-in for AlphaCLIP, used only in tests."""

    def __init__(self, out_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 8, 5, stride=4), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, out_dim)
        )
        for p in self.parameters():
            p.requires_grad_(False)
        self.out_dim = out_dim

    @torch.no_grad()
    def forward(self, rgb, mask):
        return self.net(torch.cat([rgb, mask.unsqueeze(1).to(rgb.dtype)], 1))
