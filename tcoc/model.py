"""TCOC model and training forward pass (manuscript Sec. 3, Alg. 1-2).

Training batch format (built by the data pipeline / collate function)
---------------------------------------------------------------------
G = retained tracks in the batch, C = clips, K = max retained slots per clip,
T = frames per clip, V = frames per view (4), h = decoder resolution (64).

  crops        [G, 2, V, 3, 224, 224]  augmented masked canonical crops (ImageNet-normalized)
  crop_scores  [G, 2, V]               EntitySAM quality scores s_{t,i}
  view_frames  [G, 2, V]  long         clip-frame index of every canonical crop
  track_clip   [G]        long         clip index of each track
  track_slot   [G]        long         slot index (0..K-1) of each track within its clip
  visible      [C, K, T]  bool         slot k is a retained track with a non-empty mask at t
  state_rgb    [C, T, 3, 224, 224]     full frames, normalized for the state backbone
  state_masks  [C, K, T, 224, 224]     binary EntitySAM masks at state resolution
  target_rgb   [C, T, 3, h, h]         reconstruction targets in [-1, 1]
  dec_masks    [C, K, T, h, h]         binary EntitySAM masks at decoder resolution
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import nn

from .config import TCOCConfig
from .losses import (
    entropy_loss,
    leave_one_out,
    margin_loss,
    reconstruction_loss,
    stability_loss,
    swapped_energy,
)
from .models import CanonicalEncoder, SpatialBroadcastDecoder, StateEncoder, aggregate, quantize


@dataclass
class DecodePlan:
    """Index bookkeeping for one training step (no gradients)."""

    frame_ct: torch.Tensor  # [F, 2] (clip, t) of every decoded frame
    S: int  # max slots per decoded frame
    # factual pairs: one per (decoded frame, visible slot)
    pair_frame: torch.Tensor
    pair_spos: torch.Tensor
    pair_c: torch.Tensor
    pair_k: torch.Tensor
    pair_t: torch.Tensor
    pair_code_g: torch.Tensor
    pair_code_v: torch.Tensor
    # observations (t, i, v): every canonical-view frame of every track
    obs_pair: torch.Tensor
    obs_frame: torch.Tensor
    obs_spos: torch.Tensor
    obs_g: torch.Tensor
    obs_v: torch.Tensor
    # canonical negatives: (b~^{(j,nu)}, z^{(t,i)})
    can_obs: torch.Tensor
    can_code_g: torch.Tensor
    can_code_v: torch.Tensor
    # state negatives: (b~^{(i,v_bar)}, z^{(u,i)})
    st_obs: torch.Tensor
    st_zpair: torch.Tensor

    def to(self, device):
        return DecodePlan(**{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.__dict__.items()})


def _mask_ious(masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """masks [C, K, T, H, W] -> (IoU between slots per frame [C, T, K, K],
    IoU between frames per slot [C, K, T, T])."""
    m = masks.flatten(-2).float()
    area = m.sum(-1)  # [C, K, T]
    inter_s = torch.einsum("cktp,cjtp->ctkj", m, m)
    a_s = area.permute(0, 2, 1)  # [C, T, K]
    iou_s = inter_s / (a_s[..., :, None] + a_s[..., None, :] - inter_s).clamp_min(1)
    inter_f = torch.einsum("cktp,ckup->cktu", m, m)
    iou_f = inter_f / (area[..., :, None] + area[..., None, :] - inter_f).clamp_min(1)
    return iou_s, iou_f


@torch.no_grad()
def build_decode_plan(batch: dict, cfg: TCOCConfig, rng: random.Random | None = None) -> DecodePlan:
    rng = rng or random.Random()
    vf = batch["view_frames"].cpu()
    tclip = batch["track_clip"].cpu().tolist()
    tslot = batch["track_slot"].cpu().tolist()
    visible = batch["visible"].cpu()
    C, K, T = visible.shape
    G, _, V = vf.shape

    slot_to_track = [[-1] * K for _ in range(C)]
    for g in range(G):
        slot_to_track[tclip[g]][tslot[g]] = g

    view_of: dict[tuple[int, int], int] = {}  # (track, t) -> view containing t
    track_frames: list[list[int]] = []
    for g in range(G):
        frames_g = []
        for v in range(2):
            for t in vf[g, v].tolist():
                view_of[(g, t)] = v
                frames_g.append(t)
        track_frames.append(frames_g)

    # Every frame that holds a canonical observation is decoded.
    frames = sorted({(tclip[g], t) for g in range(G) for t in track_frames[g]})
    frame_id = {ct: f for f, ct in enumerate(frames)}

    # Factual pairs: all retained visible slots of each decoded frame.
    pair_cols = {k: [] for k in ("frame", "spos", "c", "k", "t", "code_g", "code_v")}
    pair_id: dict[tuple[int, int], int] = {}
    frame_slots: list[list[int]] = []
    for f, (c, t) in enumerate(frames):
        slots = [k for k in range(K) if slot_to_track[c][k] >= 0 and bool(visible[c, k, t])]
        frame_slots.append(slots)
        for s, k in enumerate(slots):
            g = slot_to_track[c][k]
            v = view_of.get((g, t))
            # Opposite-view code if t is a canonical frame of g; otherwise a
            # randomly chosen view code (decision "option a").
            code_v = 1 - v if v is not None else rng.randrange(2)
            pair_id[(f, k)] = len(pair_cols["frame"])
            for key, val in zip(pair_cols, (f, s, c, k, t, g, code_v)):
                pair_cols[key].append(val)
    S = max((len(s) for s in frame_slots), default=1)

    iou_s, iou_f = _mask_ious(batch["state_masks"])
    iou_s, iou_f = iou_s.cpu(), iou_f.cpu()

    obs_cols = {k: [] for k in ("pair", "frame", "spos", "g", "v")}
    can_obs, can_g, can_v, st_obs, st_zpair = [], [], [], [], []
    for g in range(G):
        c, k = tclip[g], tslot[g]
        for v in range(2):
            for t in vf[g, v].tolist():
                f = frame_id[(c, t)]
                if (f, k) not in pair_id:
                    raise ValueError(f"track {g} has a canonical crop at t={t} but is not visible there")
                p = pair_id[(f, k)]
                o = len(obs_cols["pair"])
                for key, val in zip(obs_cols, (p, f, pair_cols["spos"][p], g, v)):
                    obs_cols[key].append(val)

                # Canonical negative: co-visible track with IoU < tau_can.
                cands = [k2 for k2 in frame_slots[f] if k2 != k and iou_s[c, t, k, k2] < cfg.tau_can]
                if cands:
                    k2 = rng.choice(cands)
                    can_obs.append(o)
                    can_g.append(slot_to_track[c][k2])
                    can_v.append(rng.randrange(2))

                # State negative: another frame of the same track with IoU < tau_st.
                cands = [u for u in track_frames[g] if u != t and iou_f[c, k, t, u] < cfg.tau_st]
                if cands:
                    u = rng.choice(cands)
                    st_obs.append(o)
                    st_zpair.append(pair_id[(frame_id[(c, u)], k)])

    L = lambda x: torch.tensor(x, dtype=torch.long)  # noqa: E731
    plan = DecodePlan(
        frame_ct=L(frames).view(-1, 2),
        S=S,
        **{f"pair_{k}": L(v) for k, v in pair_cols.items()},
        **{f"obs_{k}": L(v) for k, v in obs_cols.items()},
        can_obs=L(can_obs),
        can_code_g=L(can_g),
        can_code_v=L(can_v),
        st_obs=L(st_obs),
        st_zpair=L(st_zpair),
    )
    return plan.to(batch["crops"].device)


class TCOC(nn.Module):
    def __init__(self, canonical_backbone: nn.Module, state_backbone: nn.Module, cfg: TCOCConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or TCOCConfig()
        self.canonical = CanonicalEncoder(canonical_backbone, cfg)
        self.state = StateEncoder(state_backbone, cfg)
        self.decoder = SpatialBroadcastDecoder(cfg.d_trk + cfg.d_st, cfg.dec_size, cfg.dec_broadcast, cfg.dec_channels)

    # ------------------------------------------------------------------ #
    def param_groups(self, lr_backbone: float = 1e-5, lr_scratch: float = 1e-4) -> list[dict]:
        """Two learning-rate groups: fine-tuned DINOv2 blocks vs. modules trained from scratch."""
        backbone = [p for p in self.canonical.backbone.parameters() if p.requires_grad]
        ids = {id(p) for p in backbone} | {id(p) for p in self.state.backbone.parameters()}
        scratch = [p for p in self.parameters() if p.requires_grad and id(p) not in ids]
        return [{"params": backbone, "lr": lr_backbone}, {"params": scratch, "lr": lr_scratch}]

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def decode(self, b: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference / reference-based control: decode arbitrary (b, z) pairs."""
        return self.decoder(torch.cat([b.float(), z.float()], -1))

    # ------------------------------------------------------------------ #
    def forward(self, batch: dict, step: int = 0, sync_entropy: bool = False, rng: random.Random | None = None) -> dict:
        cfg = self.cfg

        # --- Algorithm 1: two-view canonical encoding ---
        a = self.canonical.frame_logits(batch["crops"])  # [G, 2, V, d]
        abar = aggregate(a, batch["crop_scores"], cfg.tau_s)  # [G, 2, d]
        b_hard, b_st = quantize(abar)
        L_stab = stability_loss(a, abar, cfg.delta)
        L_ent = entropy_loss(abar, cfg.tau_e, sync=sync_entropy)

        # --- Algorithm 2: factual + mismatched decodes in one batch ---
        plan = build_decode_plan(batch, cfg, rng)
        P, Nc, Ns = len(plan.pair_frame), len(plan.can_obs), len(plan.st_obs)

        z = self.state(
            batch["state_rgb"][plan.pair_c, plan.pair_t],
            batch["state_masks"][plan.pair_c, plan.pair_k, plan.pair_t],
        )  # [P, d_st]

        code_g = torch.cat([plan.pair_code_g, plan.can_code_g, plan.obs_g[plan.st_obs]])
        code_v = torch.cat([plan.pair_code_v, plan.can_code_v, 1 - plan.obs_v[plan.st_obs]])
        z_idx = torch.cat([torch.arange(P, device=z.device), plan.obs_pair[plan.can_obs], plan.st_zpair])
        rgb, logit = self.decoder(torch.cat([b_st[code_g, code_v].to(z.dtype), z[z_idx]], -1))
        rgb_f, rgb_c, rgb_s = rgb.split([P, Nc, Ns])
        log_f, log_c, log_s = logit.split([P, Nc, Ns])

        # --- assemble factual layers per decoded frame ---
        n_frames, S, h = len(plan.frame_ct), plan.S, rgb.shape[-1]
        dev = rgb.device
        frame_logits = torch.zeros(n_frames, S, h, h, device=dev, dtype=torch.float32)
        frame_rgb = torch.zeros(n_frames, S, 3, h, h, device=dev, dtype=torch.float32)
        frame_valid = torch.zeros(n_frames, S, dtype=torch.bool, device=dev)
        frame_masks = torch.zeros(n_frames, S, h, h, device=dev)
        idx = (plan.pair_frame, plan.pair_spos)
        frame_logits = frame_logits.index_put(idx, log_f.float())
        frame_rgb = frame_rgb.index_put(idx, rgb_f.float())
        frame_valid[idx] = True
        frame_masks[idx] = batch["dec_masks"][plan.pair_c, plan.pair_k, plan.pair_t].float()

        # --- energies ---
        of, osp = plan.obs_frame, plan.obs_spos
        O = len(of)
        Lc, M, has_other = leave_one_out(frame_logits[of], frame_rgb[of], frame_valid[of], osp)
        fm = frame_masks[of]
        omega = fm[torch.arange(O, device=dev), osp]
        y = omega / fm.sum(1).clamp_min(1)
        fc, ft = plan.frame_ct[of, 0], plan.frame_ct[of, 1]
        target = batch["target_rgb"][fc, ft]
        area = omega.sum((-2, -1))
        has_area = area > 0

        def energy(sel, rgb_new, log_new):
            return swapped_energy(
                Lc[sel], M[sel], has_other[sel], rgb_new, log_new, target[sel], omega[sel], y[sel], cfg.lambda_alpha
            )

        all_o = torch.arange(O, device=dev)
        E_pos = energy(all_o, rgb_f[plan.obs_pair], log_f[plan.obs_pair])
        L_rec = reconstruction_loss(E_pos, area)

        keep_c = has_area[plan.can_obs]
        E_can = energy(plan.can_obs, rgb_c, log_c)
        L_can = margin_loss(E_pos[plan.can_obs][keep_c], E_can[keep_c], cfg.gamma_can)
        keep_s = has_area[plan.st_obs]
        E_st = energy(plan.st_obs, rgb_s, log_s)
        L_state = margin_loss(E_pos[plan.st_obs][keep_s], E_st[keep_s], cfg.gamma_st)
        L_fact = L_can + cfg.lambda_st * L_state

        lam_ent = cfg.lambda_ent(step)
        loss = L_rec + cfg.lambda_fact * L_fact + cfg.lambda_stab * L_stab + lam_ent * L_ent

        with torch.no_grad():
            stats = {
                "code_agree": (b_hard[:, 0] == b_hard[:, 1]).all(-1).float().mean(),
                "bit_balance": (b_hard > 0).float().mean((0, 1)).sub(0.5).abs().mean(),
                "n_can": torch.tensor(float(keep_c.sum())),
                "n_state": torch.tensor(float(keep_s.sum())),
                "lambda_ent": torch.tensor(lam_ent),
            }
        return {
            "loss": loss,
            "L_rec": L_rec.detach(),
            "L_fact": L_fact.detach(),
            "L_can": L_can.detach(),
            "L_state": L_state.detach(),
            "L_stab": L_stab.detach(),
            "L_ent": L_ent.detach(),
            **stats,
        }
