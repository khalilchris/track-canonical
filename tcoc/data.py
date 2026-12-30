"""Pretraining data: clip directories -> the batch format documented in ``tcoc/model.py``."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .config import TCOCConfig
from .tracks import (CLIP, IMAGENET, canonical_crop, frame_paths, load_frame, load_tracks, normalize, resize,
                     resize_mask, retain_tracks, select_observations, to_tensor, valid_observations)


def sample_augmentation(rng: np.random.Generator, size: int) -> dict:
    """One parameter set per view, shared by its crops (Appendix "Pretraining View Construction")."""
    area, ratio = rng.uniform(0.8, 1.0), math.exp(rng.uniform(math.log(0.9), math.log(1.1)))
    w = min(size, round(size * math.sqrt(area * ratio)))
    h = min(size, round(size * math.sqrt(area / ratio)))
    return {
        "box": (int(rng.integers(size - h + 1)), int(rng.integers(size - w + 1)), h, w),
        "flip": rng.random() < 0.5,
        "jitter": None if rng.random() >= 0.8 else
        {"order": rng.permutation(4).tolist(), "brightness": rng.uniform(0.8, 1.2), "contrast": rng.uniform(0.8, 1.2),
         "saturation": rng.uniform(0.8, 1.2), "hue": rng.uniform(-0.05, 0.05)},
        "gray": rng.random() < 0.1,
        "blur": rng.uniform(0.1, 2.0) if rng.random() < 0.1 else None,
    }


def augment(x: torch.Tensor, p: dict) -> torch.Tensor:
    """x: [V, 3, S, S] in [0, 1]; the same parameters are applied to every crop."""
    import torchvision.transforms.functional as TF

    size = x.shape[-1]
    x = TF.resized_crop(x, *p["box"], [size, size], antialias=True).clamp(0, 1)
    if p["flip"]:
        x = TF.hflip(x)
    if p["jitter"]:
        for i in p["jitter"]["order"]:
            name = ("brightness", "contrast", "saturation", "hue")[i]
            x = getattr(TF, f"adjust_{name}")(x, p["jitter"][name])
    if p["gray"]:
        x = TF.rgb_to_grayscale(x, num_output_channels=3)
    if p["blur"]:
        x = TF.gaussian_blur(x, [23, 23], [p["blur"]] * 2)
    return x.clamp(0, 1)


class ClipDataset(Dataset):
    """Several roots of clip directories. Items are addressed as (root index, clip index, draw number)."""

    def __init__(self, roots, cfg: TCOCConfig, seed: int = 0):
        self.cfg, self.seed = cfg, seed
        self.clips = [sorted(p.parent for p in Path(r).glob("**/tracks.npz")) for r in roots]
        for r, c in zip(roots, self.clips):
            if not c:
                raise FileNotFoundError(f"no clip directories with tracks.npz under {r}")

    def __getitem__(self, key) -> dict:
        root, idx, draw = key
        cfg, clip = self.cfg, self.clips[root][idx]
        rng = np.random.default_rng([self.seed, root, draw])
        masks, scores, query = load_tracks(clip / "tracks.npz")
        keep = retain_tracks(masks, scores, query)
        if not len(keep):
            raise ValueError(f"{clip} has no eligible track; extract_tracks.py should not have written it")
        masks, scores = masks[keep], scores[keep]
        frames = [load_frame(p) for p in frame_paths(clip)]
        valid = valid_observations(masks, scores)

        crops, crop_scores, view_frames = [], [], []
        for k in range(len(keep)):
            sel = select_observations(valid[k], scores[k], cfg.views_per_track * cfg.frames_per_view)
            views = [sel[0::2], sel[1::2]]  # observations {1,3,5,7} and {2,4,6,8}
            view_frames.append(np.stack(views))
            crop_scores.append(np.stack([scores[k][v] for v in views]))
            crops.append(torch.stack([
                normalize(augment(torch.stack([canonical_crop(frames[t], masks[k, t], cfg.crop_size) for t in v]),
                                  sample_augmentation(rng, cfg.crop_size)), IMAGENET) for v in views]))
        images = [to_tensor(f) for f in frames]
        per_mask = lambda size: torch.stack([torch.stack([resize_mask(m, size) for m in tr]) for tr in masks])  # noqa: E731
        return {
            "crops": torch.stack(crops), "crop_scores": torch.from_numpy(np.stack(crop_scores)).float(),
            "view_frames": torch.from_numpy(np.stack(view_frames)).long(),
            "visible": torch.from_numpy(masks.any((-2, -1))),
            "state_rgb": torch.stack([normalize(resize(x, cfg.state_size), CLIP) for x in images]),
            "state_masks": per_mask(cfg.state_size),
            "target_rgb": torch.stack([resize(x, cfg.dec_size) * 2 - 1 for x in images]),
            "dec_masks": per_mask(cfg.dec_size),
        }


def collate(items: list[dict]) -> dict:
    K = max(len(x["visible"]) for x in items)

    def pad(x):  # [k, ...] -> [K, ...]
        return torch.cat([x, x.new_zeros(K - len(x), *x.shape[1:])])

    n = [len(x["visible"]) for x in items]
    return {
        **{k: torch.cat([x[k] for x in items]) for k in ("crops", "crop_scores", "view_frames")},
        **{k: torch.stack([x[k] for x in items]) for k in ("state_rgb", "target_rgb")},
        **{k: torch.stack([pad(x[k]) for x in items]) for k in ("visible", "state_masks", "dec_masks")},
        "track_clip": torch.repeat_interleave(torch.arange(len(items)), torch.tensor(n)),
        "track_slot": torch.cat([torch.arange(k) for k in n]),
    }


class BalancedSampler(Sampler):
    """Equal clips per root in each global batch; every root is reshuffled only once it is exhausted.

    The stream depends on (seed, step) alone, so it can resume at any step and is the same for every ablation.
    """

    def __init__(self, sizes, per_root: int, steps: int, seed=0, start=0, rank=0, world=1):
        if per_root % world:
            raise ValueError(f"{per_root} clips per dataset cannot be split evenly over {world} GPUs")
        self.sizes, self.per_root, self.steps = sizes, per_root, steps
        self.seed, self.start, self.rank, self.world = seed, start, rank, world

    def __len__(self):
        return self.steps - self.start

    def __iter__(self):
        perms: dict[int, tuple[int, np.ndarray]] = {}
        for step in range(self.start, self.steps):
            batch = []
            for root, n in enumerate(self.sizes):
                for draw in range(step * self.per_root + self.rank, (step + 1) * self.per_root, self.world):
                    epoch, i = divmod(draw, n)
                    if perms.get(root, (-1,))[0] != epoch:
                        perms[root] = (epoch, np.random.default_rng([self.seed, root, epoch]).permutation(n))
                    batch.append((root, int(perms[root][1][i]), draw))
            yield batch
