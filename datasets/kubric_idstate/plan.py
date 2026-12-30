"""Step 1: sample the full benchmark specification (no rendering, no Kubric needed).

    python plan.py --out data/kubric_idstate --cache data/kubric_assets [--scale 0.001]

Writes splits.json, videos.jsonl (one scene per line) and groups.jsonl (factorial groups).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import assets
import config as C


def split_handles(gso: dict) -> dict[str, dict[str, str]]:
    """{split: {handle: family}} with disjoint families."""
    out = {}
    for split, families in C.FAMILIES.items():
        out[split] = {h: a["metadata"]["category"] for h, a in sorted(gso["assets"].items())
                      if a["metadata"].get("category") in families}
    return out


class Deck:
    """Draws handles in reshuffled passes, so all identities are rendered about equally often."""

    def __init__(self, items, rng):
        self.items, self.rng, self.pile = list(items), rng, []

    def draw(self, n: int, exclude=()) -> list[str]:
        assert n <= len(set(self.items) - set(exclude)), "not enough distinct handles"
        out, skipped = [], []
        while len(out) < n:
            if not self.pile:
                self.pile = [self.items[i] for i in self.rng.permutation(len(self.items))]
            h = self.pile.pop()
            if h in out or h in exclude:
                skipped.append(h)
            else:
                out.append(h)
        self.pile.extend(s for s in skipped if s not in exclude)
        return out


def log_uniform(rng, lo, hi, size=None):
    return np.exp(rng.uniform(math.log(lo), math.log(hi), size))


def sample_camera(rng) -> dict:
    """Linear camera path inside a half-sphere shell, looking at the origin."""
    lo, hi = C.CAMERA_SHELL

    def ok(p):
        return lo <= np.linalg.norm(p) <= hi and p[2] >= C.CAMERA_MIN_HEIGHT

    while True:
        start = rng.uniform([-hi, -hi, 0], [hi, hi, hi])
        step = rng.normal(size=3)
        end = start + step / np.linalg.norm(step) * rng.uniform(0, C.CAMERA_MAX_MOVE)
        if ok(start) and ok(end):
            return {"start": start.tolist(), "end": end.tolist()}


def sample_light(rng) -> dict:
    az = rng.uniform(0, 360)
    return {
        "azimuth": [az, az + rng.uniform(-C.SUN_AZIMUTH_DRIFT, C.SUN_AZIMUTH_DRIFT)],
        "elevation": rng.uniform(*C.SUN_ELEVATION, size=2).tolist(),
        "intensity": log_uniform(rng, *C.SUN_INTENSITY, size=2).tolist(),
        "ambient": float(log_uniform(rng, *C.AMBIENT_INTENSITY)),
    }


def make_plan(gso: dict, hdri: dict, seed: int, scale: float = 1.0):
    handles = split_handles(gso)
    backgrounds = sorted(hdri["assets"])
    videos, groups = [], []
    for s, split in enumerate(C.SPLIT_VIDEOS):
        rng = np.random.default_rng([seed, s])
        deck = Deck(handles[split], rng)
        n = max(2, round(C.SPLIT_VIDEOS[split] * scale))
        ids = [f"{split}_{i:05d}" for i in range(n)]
        for vid in ids:
            objs = deck.draw(int(rng.integers(C.MIN_OBJECTS, C.MAX_OBJECTS + 1)))
            videos.append({
                "id": vid, "split": split,
                "seed": int(rng.integers(1, 2**31 - 1)),
                "background": backgrounds[rng.integers(len(backgrounds))],
                "objects": [{"handle": h, "family": handles[split][h],
                             "size": float(log_uniform(rng, *C.OBJECT_SIZE))} for h in objs],
                "camera": sample_camera(rng), "light": sample_light(rng),
            })
        n_groups = min(n, math.ceil(C.FACTORIAL_GROUPS.get(split, 0) * scale))
        by_id = {v["id"]: v for v in videos}
        for base in sorted(rng.choice(ids, n_groups, replace=False)):
            present = [o["handle"] for o in by_id[base]["objects"]]
            groups.append({"id": f"group_{base}", "split": split, "base": str(base),
                           "sources": deck.draw(C.GALLERY_SIZE - 1, exclude=present)})
    return handles, videos, groups


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0, help="fraction of the full benchmark, for trial runs")
    args = ap.parse_args()
    if (args.out / "videos.jsonl").exists():
        raise SystemExit(f"{args.out} already holds a plan; use a new --out directory")

    handles, videos, groups = make_plan(
        assets.manifest("GSO", args.cache), assets.manifest("HDRI_haven", args.cache), args.seed, args.scale)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "splits.json").write_text(json.dumps(
        {"seed": args.seed, "scale": args.scale, "families": C.FAMILIES, "handles": handles}, indent=1))
    for name, rows in (("videos", videos), ("groups", groups)):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for split in C.SPLIT_VIDEOS:
        print(f"{split}: {len(handles[split])} identities, {sum(v['split'] == split for v in videos)} videos, "
              f"{sum(g['split'] == split for g in groups)} factorial groups")


if __name__ == "__main__":
    main()
