"""Paths and helpers shared by the render and protocol steps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import config as C


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def clip_dir(root, clip: str, source: str | None = None) -> Path:
    """videos/<video id> or factorial/<group id>/<source handle>."""
    return Path(root) / "videos" / clip if source is None else Path(root) / "factorial" / clip / source


def valid_observations(state: dict) -> np.ndarray:
    """[K, T] bool: the object is sufficiently visible."""
    return (state["visible_fraction"] >= C.MIN_VISIBLE_FRACTION) & (state["visible_pixels"] >= C.MIN_VISIBLE_PIXELS)


def target_slot(state: dict) -> int:
    """Slot replaced in a factorial group: most valid frames, then highest mean visibility."""
    return int(np.argmax(valid_observations(state).sum(1) + state["visible_fraction"].mean(1)))
