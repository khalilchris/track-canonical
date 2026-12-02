from __future__ import annotations

import torch
from torch import nn

from ..config import TCOCConfig
from .heads import RMSNorm, mlp


def aggregate(a: torch.Tensor, scores: torch.Tensor, tau_s: float, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Quality-weighted aggregation, Eq. (app-view-aggregate).

    a: [..., N, d] frame logits; scores: [..., N] EntitySAM quality; valid: [..., N].
    """
    logits = scores.float() / tau_s
    if valid is not None:
        logits = logits.masked_fill(~valid, float("-inf"))
    w = torch.softmax(logits, dim=-1)
    return (w.unsqueeze(-1) * a).sum(-2)


def quantize(abar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sign code (>=0 -> +1) and its straight-through form, Eq. (app-view-code)."""
    b = torch.where(abar >= 0, torch.ones_like(abar), -torch.ones_like(abar))
    b_st = abar + (b - abar).detach()
    return b, b_st


class CanonicalEncoder(nn.Module):
    """a_t = RMSNorm(g_psi(f_phi(crop)))."""

    def __init__(self, backbone: nn.Module, cfg: TCOCConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone
        self.head = mlp(backbone.out_dim, cfg.head_hidden, cfg.d_trk)
        self.norm = RMSNorm(cfg.rms_eps)

    def frame_logits(self, crops: torch.Tensor) -> torch.Tensor:
        """crops: [..., 3, H, W] -> [..., d_trk]."""
        lead = crops.shape[:-3]
        a = self.norm(self.head(self.backbone(crops.reshape(-1, *crops.shape[-3:]))))
        return a.view(*lead, -1)

    @torch.no_grad()
    def encode_fragment(self, crops: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Inference: unaugmented crops [..., N, 3, H, W] -> exact code in {-1,+1}^d."""
        a = self.frame_logits(crops)
        return quantize(aggregate(a, scores, self.cfg.tau_s))[0]


class StateEncoder(nn.Module):
    """z = MLP(AlphaCLIP([x_t; m_t])). The backbone is frozen."""

    def __init__(self, backbone: nn.Module, cfg: TCOCConfig):
        super().__init__()
        self.backbone = backbone
        self.head = mlp(backbone.out_dim, cfg.head_hidden, cfg.d_st)

    def forward(self, rgb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feat = self.backbone(rgb, mask)
        return self.head(feat.float())
