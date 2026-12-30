"""Step 3: turn the rendered clips into the evaluation protocols of the manuscript (no Kubric needed).

    python build_protocols.py --root ROOT

Writes to ROOT/protocols:
  normalization.json      state mean/std over valid probe_train observations only
  probe_{split}.npz       leakage probes: fragments and their mean-pooled standardized states
  within_track.jsonl      primary stability retrieval, and Track-ID-from-z (same trajectory for all items)
  cross_rendering.jsonl   retrieval across independent renderings of one Kubric handle
  recomposition.jsonl     counterfactual canonical-state recomposition
A fragment is {"clip", "slot", "frames"}; "clip" is relative to ROOT. "positive"/"target" index the gallery.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import config as C
from geometry import ATTRIBUTES, state_vectors
from layout import clip_dir, read_jsonl, target_slot, valid_observations


def two_fragments(valid: np.ndarray, rng) -> list[list[int]] | None:
    """Two disjoint runs of FRAGMENT_LEN consecutive valid observations, in random order."""
    idx, n = np.flatnonzero(valid), C.FRAGMENT_LEN
    if len(idx) < 2 * n:
        return None
    slack = len(idx) - 2 * n
    a, b = np.sort(rng.integers(0, slack + 1, 2))
    frags = [idx[a:a + n].tolist(), idx[b + n:b + 2 * n].tolist()]
    return frags if rng.random() < 0.5 else frags[::-1]


def load_state(path: Path) -> dict:
    with np.load(path / "state.npz") as f:
        return dict(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-missing", action="store_true", help="build from a partially rendered plan")
    args = ap.parse_args()
    root, rng = args.root, np.random.default_rng(args.seed)
    rel = lambda p: p.relative_to(root).as_posix()  # noqa: E731

    videos, groups = read_jsonl(root / "videos.jsonl"), read_jsonl(root / "groups.jsonl")
    expected = [clip_dir(root, v["id"]) for v in videos] + [clip_dir(root, g["id"], h) for g in groups for h in g["sources"]]
    missing = [p for p in expected if not p.exists()]
    if missing and not args.allow_missing:
        raise SystemExit(f"{len(missing)} of {len(expected)} clips are not rendered, e.g. {missing[0]}")
    out = root / "protocols"
    out.mkdir(exist_ok=True)

    def write(name, rows):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{name}: {len(rows)} queries " + str({s: sum(r['split'] == s for r in rows) for s in C.SPLIT_VIDEOS}))

    # --- base videos: states, fragments, and an index of renderings per handle ---
    states, tracks, by_handle = {}, defaultdict(list), defaultdict(list)
    for v in videos:
        path = clip_dir(root, v["id"])
        if not path.exists():
            continue
        s = load_state(path)
        valid, q = valid_observations(s), state_vectors(s)
        states[v["id"]] = (s, valid)
        for k, o in enumerate(v["objects"]):
            frags = two_fragments(valid[k], rng)
            track = {"clip": rel(path), "slot": k, "handle": o["handle"], "frags": frags, "q": q[k], "valid": valid[k]}
            tracks[v["split"]].append(track)
            if frags:
                by_handle[(v["split"], o["handle"])].append(track)

    # --- normalization (probe_train only) and probe targets ---
    obs = np.concatenate([t["q"][t["valid"]] for t in tracks["probe_train"]])
    mean, std = obs.mean(0), obs.std(0)
    std = np.where(std < 1e-6, 1.0, std)
    (out / "normalization.json").write_text(json.dumps({
        "mean": mean.tolist(), "std": std.tolist(), "num_observations": len(obs),
        "attributes": {k: [a.start, a.stop] for k, a in ATTRIBUTES.items()}}, indent=1))
    for split in C.SPLIT_VIDEOS:
        rows = [(t, f) for t in tracks[split] if t["frags"] for f in t["frags"]]
        np.savez_compressed(
            out / f"probe_{split}.npz", clip=np.array([t["clip"] for t, _ in rows]),
            slot=np.array([t["slot"] for t, _ in rows]), handle=np.array([t["handle"] for t, _ in rows]),
            frames=np.array([f for _, f in rows], int).reshape(-1, C.FRAGMENT_LEN),
            target=np.array([((t["q"][f] - mean) / std).mean(0) for t, f in rows]).reshape(-1, len(mean)))
        print(f"probe_{split}: {len(rows)} fragments")

    def fragment(track, i):
        return {"clip": track["clip"], "slot": track["slot"], "frames": track["frags"][i]}

    # --- cross-rendering retrieval: positive = same handle in another video ---
    cross = []
    for split in ("val", "test"):
        handles = sorted(h for s, h in by_handle if s == split)
        for h in handles:
            pool = by_handle[(split, h)]
            others = [x for x in handles if x != h]
            if len(others) < C.GALLERY_SIZE - 1:
                break
            for query in pool:
                positives = [t for t in pool if t["clip"] != query["clip"]]
                # distractors never come from the query's or positive's video, so scene context gives no cue
                if not positives:
                    continue
                pos = positives[rng.integers(len(positives))]
                gallery = [fragment(pos, 0)]
                for x in rng.permutation(others):
                    cand = [t for t in by_handle[(split, x)] if t["clip"] not in (query["clip"], pos["clip"])]
                    if cand:
                        gallery.append(fragment(cand[rng.integers(len(cand))], 0))
                    if len(gallery) == C.GALLERY_SIZE:
                        break
                if len(gallery) < C.GALLERY_SIZE:
                    continue
                order = rng.permutation(C.GALLERY_SIZE)
                cross.append({"split": split, "handle": h, "query": fragment(query, 0),
                              "gallery": [gallery[i] for i in order], "positive": int(np.argmin(order))})
    write("cross_rendering", cross)

    # --- factorial groups ---
    specs = {v["id"]: v for v in videos}
    within, recomposition, dropped, no_source = [], [], 0, 0
    for g in groups:
        paths = [clip_dir(root, g["base"])] + [clip_dir(root, g["id"], h) for h in g["sources"]]
        if not all(p.exists() for p in paths):
            dropped += 1
            continue
        slot = target_slot(states[g["base"]][0])
        handles = [specs[g["base"]]["objects"][slot]["handle"]] + g["sources"]
        # Only frames where all identities are visible, so every gallery item uses the same frames.
        common = np.all([valid_observations(load_state(p))[slot] for p in paths], 0)
        frags = two_fragments(common, rng)
        if frags is None:
            dropped += 1
            continue
        clips = [rel(p) for p in paths]
        gallery = [{"clip": c, "slot": slot, "frames": frags[1]} for c in clips]
        for j, h in enumerate(handles):
            within.append({"split": g["split"], "group": g["id"], "handle": h,
                           "query": {"clip": clips[j], "slot": slot, "frames": frags[0]},
                           "gallery": gallery, "positive": j})
        for j, h in enumerate(handles[1:], start=1):
            sources = [t for t in by_handle[(g["split"], h)] if t["clip"] != clips[0]]  # r' != r
            if not sources:
                no_source += 1
                continue
            t = int(rng.choice(np.flatnonzero(common)))
            recomposition.append({
                "split": g["split"], "group": g["id"], "source_handle": h,
                "source": fragment(sources[rng.integers(len(sources))], 0),
                "state": {"clip": clips[0], "slot": slot, "frame": t},
                "candidates": clips, "target": j})
    write("within_track", within)
    write("recomposition", recomposition)
    print(f"dropped groups (unrendered or <{2 * C.FRAGMENT_LEN} common valid frames): {dropped}; "
          f"recompositions without an independent source rendering: {no_source}")


if __name__ == "__main__":
    main()
