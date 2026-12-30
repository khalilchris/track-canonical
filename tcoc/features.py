"""Frozen encoding of tracks and fragments for evaluation (no augmentation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import TCOC
from .models import aggregate, quantize
from .tracks import (CLIP, IMAGENET, canonical_crop, frame_paths, load_frame, load_tracks, normalize, resize,
                     resize_mask, retain_tracks, to_tensor)


class Clip:
    """Frames and supplied tracks of one clip directory."""

    def __init__(self, path):
        self.path = Path(path)
        self.frames = [load_frame(p) for p in frame_paths(self.path)]

    def use_entitysam(self):
        masks, scores, query = load_tracks(self.path / "tracks.npz")
        keep = retain_tracks(masks, scores, query, max_tracks=None)
        self.masks, self.scores = masks[keep], scores[keep]
        return self


def kubric_clip(path, mask_source: str) -> Clip:
    """Clip with ``slot_track``: the supplied track of every Kubric slot, and ``fallback`` flags.

    'gt' uses simulator masks plus the background. 'entitysam' assigns each slot the track with the highest
    spatio-temporal IoU; slots below 0.5 fall back to the simulator mask so that all methods keep the same queries.
    """
    clip = Clip(path)
    seg = np.stack([np.asarray(Image.open(p)) for p in sorted(Path(path).glob("seg_*.png"))])
    with np.load(Path(path) / "state.npz") as f:
        K = len(f["size"])
    gt = np.stack([seg == k + 1 for k in range(K)])
    clip.gt, ones = gt, np.ones(gt.shape[:2], np.float32)
    if mask_source == "gt":
        clip.masks = np.concatenate([gt, (seg == 0)[None]])
        clip.scores = np.concatenate([ones, ones[:1]])
        clip.slot_track, clip.fallback = list(range(K)), [False] * K
        return clip
    clip.use_entitysam()
    clip.slot_track, clip.fallback = [], []
    masks, scores, used = list(clip.masks), list(clip.scores), set()
    for k in range(K):
        iou = [0.0 if i in used else (m & gt[k]).sum() / max(1, (m | gt[k]).sum()) for i, m in enumerate(clip.masks)]
        best = int(np.argmax(iou)) if iou else -1
        ok = best >= 0 and iou[best] >= 0.5
        if ok:
            used.add(best)
        else:
            best = len(masks)
            masks.append(gt[k]), scores.append(ones[k])
        clip.slot_track.append(best), clip.fallback.append(not ok)
    clip.masks, clip.scores = np.stack(masks), np.stack(scores)
    return clip


class Encoder:
    def __init__(self, model: TCOC, device):
        self.model, self.cfg, self.device = model, model.cfg, device

    @torch.no_grad()
    def canonical(self, clip: Clip, track: int, frames) -> dict | None:
        """Independent code of one fragment; frames with an empty mask are left out."""
        frames = [t for t in frames if clip.masks[track, t].any()]
        if not frames:
            return None
        crops = torch.stack([normalize(canonical_crop(clip.frames[t], clip.masks[track, t], self.cfg.crop_size), IMAGENET)
                             for t in frames]).to(self.device)
        a = self.model.canonical.frame_logits(crops)
        abar = aggregate(a, torch.from_numpy(clip.scores[track, frames]).to(self.device), self.cfg.tau_s)
        return {"a": a.cpu().numpy(), "abar": abar.cpu().numpy(), "b": quantize(abar)[0].cpu().numpy()}

    @torch.no_grad()
    def state(self, clip: Clip, track: int, frames) -> np.ndarray:
        """Per-frame state codes [len(frames), d_st]; zeros where the mask is empty."""
        z = np.zeros((len(frames), self.cfg.d_st), np.float32)
        seen = [i for i, t in enumerate(frames) if clip.masks[track, t].any()]
        if seen:
            rgb = torch.stack([normalize(resize(to_tensor(clip.frames[frames[i]]), self.cfg.state_size), CLIP) for i in seen])
            m = torch.stack([resize_mask(clip.masks[track, frames[i]], self.cfg.state_size) for i in seen])
            z[seen] = self.model.state(rgb.to(self.device), m.to(self.device)).float().cpu().numpy()
        return z

    def pooled_state(self, clip: Clip, track: int, frames) -> np.ndarray:
        seen = [t for t in frames if clip.masks[track, t].any()]
        return self.state(clip, track, seen or list(frames)[:1]).mean(0)
