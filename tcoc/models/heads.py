import torch
from torch import nn


class RMSNorm(nn.Module):
    """RMSNorm *without* a learnable gain.

    Eq. (app-frame-logits): a / sqrt(mean(a^2) + eps). A learnable gain would
    let the model inflate logit scale, which is exactly what the paper says
    the normalization is there to prevent.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))
