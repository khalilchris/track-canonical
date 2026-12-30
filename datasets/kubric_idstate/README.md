# Kubric-IDState generator

Generates the controlled benchmark described in the manuscript (Sec. 4.1 and Appendix "Kubric-IDState"):
10,000 videos of 32 frames with 3-8 objects, split 6,000 / 2,000 / 2,000 into probe-training, validation and
test partitions with disjoint object families.

> **Provenance.** This is an implementation written from the manuscript's description. It has not been verified
> to be the code that produced the data behind the published numbers, and its videos will differ from those.

## Usage

Planning and protocol building need Python 3.9+, numpy and Pillow. Rendering needs Docker.

```bash
cd datasets/kubric_idstate
DATA=$PWD/../../data; mkdir -p $DATA

# 1. sample the full specification (add --scale 0.001 for a trial run with 10 videos)
python plan.py --out $DATA/kubric_idstate --cache $DATA/kubric_assets

# 2. simulate and render; resumable, and shardable over machines with --shard i/n
RUN="docker run --rm --platform linux/amd64 -v $PWD:/code:ro -v $DATA:/data kubricdockerhub/kubruntu:latest"
$RUN python3 /code/generate.py --root /data/kubric_idstate --cache /data/kubric_assets --only videos
$RUN python3 /code/generate.py --root /data/kubric_idstate --cache /data/kubric_assets --only factorial

# 3. build the evaluation protocols
python build_protocols.py --root $DATA/kubric_idstate
```

Assets (Google Scanned Objects, HDRI Haven, KuBasic) are downloaded once from the public Kubric bucket.

## Output

| Path | Content |
|---|---|
| `splits.json`, `videos.jsonl`, `groups.jsonl` | partitions and every sampled scene parameter |
| `videos/<id>/` | base videos |
| `factorial/<group>/<handle>/` | the base video re-rendered with one object replaced by `<handle>` |
| `*/rgb_TT.png`, `*/seg_TT.png` | frame; instance mask (0 = background, k+1 = slot k) |
| `*/state.npz`, `*/meta.json` | per-frame object, camera and light state; scene specification and Kubric handles |
| `protocols/` | normalization statistics, probe targets and retrieval / recomposition queries |

The 17-dimensional state vector is position (3), pose (6, sin/cos of XYZ Euler angles), log scale (1), visible
fraction (1) and illumination (6: sin/cos of sun azimuth and elevation, log sun and log ambient intensity),
standardized with probe-training statistics only.

A factorial group replays the recorded trajectories, camera, light and background, so 32 identities share one
state trajectory. It serves the matched-gallery stability test, Track-ID-from-z, and the exact counterfactual
targets. The replacement keeps the bounding-box center, rotation and longest side of the original object. Physics
is not re-run, so differently shaped objects can touch or intersect their surroundings, and the visible fraction
can change with shape; the actual value is stored.

## Choices the manuscript leaves open

These are marked `[choice]` in `config.py`:

- **Objects and families.** Google Scanned Objects; a family is a GSO category. Uncategorized objects are unused.
- **Factorial groups.** 64 test and 16 validation groups, rendered in addition to the 10,000 videos.
- **State frame.** Position, pose and light direction are relative to the camera.
- **Visible fraction.** Visible pixels over the unoccluded silhouette, counting parts outside the frame.
- **Valid observation.** Visible fraction of at least 0.10 and at least 64 visible pixels.
- **Rendering.** 256x256, 12 fps, 64 samples per pixel; sun plus uniform ambient light, HDRI background.
- **Physics, camera and light ranges.** See `config.py`.
