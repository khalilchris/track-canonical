"""TCOC objectives (manuscript Appendix A)."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F

_NEG = -1e9  # finite "minus infinity": keeps logsumexp gradients NaN-free


def _masked_mean(x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    if valid is None:
        return x.mean()
    n = valid.sum()
    return (x * valid).sum() / n.clamp_min(1)


# --------------------------------------------------------------------------- #
# Canonical-code regularizers
# --------------------------------------------------------------------------- #
def stability_loss(a: torch.Tensor, abar: torch.Tensor, delta: float, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-view sign-margin loss, Eq. (app-stability).

    a:    [G, 2, V, d] frame logits of both views
    abar: [G, 2, d]    view aggregates
    valid:[G, 2, V]    optional frame validity
    Each frame of view v is compared with the aggregate of the opposite view.
    """
    opp = abar.flip(1)  # opp[:, v] = abar[:, 3 - v]
    rho = opp.abs().amin(-1)  # [G, 2] distance to nearest sign boundary
    dist_inf = (a - opp.unsqueeze(2)).abs().amax(-1)  # [G, 2, V]
    hinge = F.relu(delta + dist_inf - rho.unsqueeze(-1))
    return _masked_mean(hinge, valid)


def binary_entropy(p: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    p = p.clamp(eps, 1 - eps)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def entropy_loss(abar: torch.Tensor, tau_e: float, sync: bool = False) -> torch.Tensor:
    """Per-bit utilization loss, Eq. (app-entropy).

    mean_{i,v} h(p_{i,v,r}) - h(mean_{i,v} p_{i,v,r}), averaged over bits.
    With ``sync=True`` batch statistics are all-reduced across ranks (with grad).
    """
    p = torch.sigmoid(2 * abar.float() / tau_e).flatten(0, -2)  # [N, d]
    sum_h = binary_entropy(p).sum(0)
    sum_p = p.sum(0)
    n = torch.tensor(float(p.shape[0]), device=p.device)
    if sync and dist.is_available() and dist.is_initialized():
        from torch.distributed.nn.functional import all_reduce

        sum_h, sum_p = all_reduce(sum_h), all_reduce(sum_p)
        dist.all_reduce(n)
    return (sum_h / n - binary_entropy(sum_p / n)).mean()


# --------------------------------------------------------------------------- #
# Reconstruction energy with single-slot replacement
# --------------------------------------------------------------------------- #
def leave_one_out(frame_logits: torch.Tensor, frame_rgb: torch.Tensor, frame_valid: torch.Tensor, slot: torch.Tensor):
    """Composite of all *other* slots of a frame.

    frame_logits: [O, S, h, w]; frame_rgb: [O, S, 3, h, w]; frame_valid: [O, S] bool; slot: [O]
    Returns (L, M, has_other):
      L [O, h, w]   = logsumexp_{j != i} alpha_j
      M [O, 3, h, w]= sum_{j != i} softmax_j(alpha) rgb_j  (composite of the others)
    Replacing slot i by (rgb', alpha') then gives
      pi_i = sigmoid(alpha' - L),  x_hat = (1 - pi_i) M + pi_i rgb'
    which equals the full softmax composition of Eq. (app-composition).
    """
    O, S = frame_valid.shape
    others = frame_valid.clone()
    others[torch.arange(O, device=slot.device), slot] = False
    logits = frame_logits.float().masked_fill(~others[:, :, None, None], _NEG)
    L = torch.logsumexp(logits, dim=1)
    w = torch.softmax(logits, dim=1) * others[:, :, None, None]
    M = (w.unsqueeze(2) * frame_rgb.float()).sum(1)
    has_other = others.any(1)
    return L, M, has_other


def swapped_energy(
    L: torch.Tensor,
    M: torch.Tensor,
    has_other: torch.Tensor,
    rgb: torch.Tensor,
    logit: torch.Tensor,
    target: torch.Tensor,
    omega: torch.Tensor,
    y: torch.Tensor,
    lambda_alpha: float,
) -> torch.Tensor:
    """Foreground energy E_{t,i}(b, z), Eq. (app-energy).

    rgb [O,3,h,w], logit [O,h,w]: the candidate layer for slot i.
    target [O,3,h,w]: frame; omega [O,h,w]: binary EntitySAM mask of slot i;
    y [O,h,w]: normalized alpha target m_i / sum_j m_j.
    Returns [O] energies (0 where omega is empty).
    """
    rgb, logit = rgb.float(), logit.float()
    ho = has_other[:, None, None]
    log_pi = torch.where(ho, F.logsigmoid(logit - L), torch.zeros_like(logit))
    pi = log_pi.exp().unsqueeze(1)
    x_hat = torch.where(ho.unsqueeze(1), (1 - pi) * M + pi * rgb, rgb)
    per_pix = (target.float() - x_hat).pow(2).sum(1) - lambda_alpha * y * log_pi
    omega = omega.float()
    return (per_pix * omega).sum((-2, -1)) / omega.sum((-2, -1)).clamp_min(1)


def reconstruction_loss(E_pos: torch.Tensor, area: torch.Tensor) -> torch.Tensor:
    """Area-weighted mean of factual energies, Eq. (app-reconstruction)."""
    area = area.float()
    return (area * E_pos).sum() / area.sum().clamp_min(1)


def margin_loss(E_pos: torch.Tensor, E_neg: torch.Tensor, gamma: float) -> torch.Tensor:
    """[gamma + E+ - E-]_+ averaged over eligible observations (empty -> 0)."""
    if E_neg.numel() == 0:
        return E_pos.sum() * 0.0
    return F.relu(gamma + E_pos - E_neg).mean()
