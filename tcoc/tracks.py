"""Clip directories: frames, cached EntitySAM tracks, track filtering and encoder inputs.

A clip directory holds its frames (``*.jpg`` or ``rgb_*.png``, in name order) and ``tracks.npz``:
  masks   packed bits of a [N, T, H, W] bool array      scores [N, T] EntitySAM quality
  shape   (N, T, H, W)                                  query  [N] EntitySAM query index
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))

MIN_QUALITY, MIN_OBSERVATIONS, MIN_VISIBILITY, MAX_TRACKS = 0.70, 8, 0.50, 8  # [paper]


# ---------------------------------------------------------------- storage
def frame_paths(clip) -> list[Path]:
    clip = Path(clip)
    return sorted(clip.glob("rgb_*.png")) or sorted(clip.glob("*.jpg"))


def load_frame(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def save_tracks(path, masks: np.ndarray, scores: np.ndarray, query: np.ndarray) -> None:
    np.savez_compressed(path, masks=np.packbits(masks), shape=np.array(masks.shape),
                        scores=scores.astype(np.float32), query=query)


def load_tracks(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as f:
        shape = tuple(int(n) for n in f["shape"])
        masks = np.unpackbits(f["masks"], count=int(np.prod(shape))).reshape(shape).astype(bool)
        return masks, f["scores"], f["query"]


# ---------------------------------------------------------------- selection (Appendix "Representation Pretraining")
def valid_observations(masks, scores, min_quality=MIN_QUALITY) -> np.ndarray:
    """[N, T] bool: non-empty mask with sufficient quality."""
    return masks.any((-2, -1)) & (scores >= min_quality)


def retain_tracks(masks, scores, query, max_tracks: int | None = MAX_TRACKS) -> np.ndarray:
    """Indices of retained tracks, best first: mean quality, then visible duration, then query index."""
    visible, valid = masks.any((-2, -1)), valid_observations(masks, scores)
    keep = np.flatnonzero((valid.sum(1) >= MIN_OBSERVATIONS) & (visible.mean(1) >= MIN_VISIBILITY))
    quality = np.array([scores[i][valid[i]].mean() for i in keep])
    order = np.lexsort((query[keep], -visible[keep].sum(1), -quality))
    return keep[order][:max_tracks]


def select_observations(valid: np.ndarray, scores: np.ndarray, n: int = 8) -> np.ndarray:
    """Best-quality frame of each of n contiguous groups of valid observations (earlier frame on ties)."""
    groups = np.array_split(np.flatnonzero(valid), n)
    return np.array([g[np.argmax(scores[g])] for g in groups if len(g)])


# ---------------------------------------------------------------- encoder inputs
def normalize(x: torch.Tensor, stats) -> torch.Tensor:
    mean, std = (torch.tensor(s, dtype=x.dtype, device=x.device).view(3, 1, 1) for s in stats)
    return (x - mean) / std


def to_tensor(frame: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.array(frame)).permute(2, 0, 1).float() / 255


def resize(x: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(x[None], (size, size), mode="bilinear", antialias=True, align_corners=False)[0].clamp(0, 1)


def resize_mask(m: np.ndarray, size: int) -> torch.Tensor:
    """Binary mask at a new resolution: pixels at least half covered."""
    x = torch.from_numpy(np.asarray(m)).float()[None, None]
    return F.interpolate(x, (size, size), mode="bilinear", antialias=True, align_corners=False)[0, 0] >= 0.5


def canonical_crop(frame: np.ndarray, mask: np.ndarray, size: int = 224) -> torch.Tensor:
    """CropResize(x * m) in [0, 1], before augmentation and normalization."""
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    box = np.s_[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    return resize(to_tensor(frame[box] * mask[box][..., None]), size)
