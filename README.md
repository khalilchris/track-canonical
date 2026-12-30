# Track-Canonical Object Coding (TCOC)

Code for "Track-Canonical Object Coding for Factorized Video Representations". TCOC factorizes an object track
into a 16-bit canonical code shared by its observations and a continuous state code per frame.

| Path | Content |
|---|---|
| `tcoc/` | model, objectives, data pipeline, metrics |
| `scripts/extract_tracks.py` | caches EntitySAM tracks |
| `scripts/train.py` | representation pretraining |
| `scripts/eval_kubric.py` | stability, cross-rendering, leakage and recomposition on Kubric-IDState |
| `scripts/eval_downstream.py` | point tracking, object depth and fragment association readouts |
| `datasets/kubric_idstate/` | Kubric-IDState generator ([README](datasets/kubric_idstate/README.md)) |

## Setup

Python 3.10+ and an NVIDIA GPU; ffmpeg for decoding the pretraining videos.

```bash
pip install -r requirements.txt
```

External models, not included here:

- **EntitySAM**: clone and install [ymq2017/entitysam](https://github.com/ymq2017/entitysam) and download its
  [checkpoint](https://huggingface.co/mqye/entitysam).
- **AlphaCLIP** ViT-L/14 visual checkpoint from [SunzeY/AlphaCLIP](https://github.com/SunzeY/AlphaCLIP).
- **DINOv2** ViT-B/14 is downloaded automatically.

## Training

```bash
# 1. sample 16-frame clips and cache their tracks (ego4d.txt lists one video path per line)
ES="--entitysam ../entitysam --ckpt ../entitysam/checkpoints/vit-l/model_0009999.pth"
python scripts/extract_tracks.py $ES --videos ego4d.txt --out data/ego4d
python scripts/extract_tracks.py $ES --videos kinetics.txt --out data/kinetics700

# 2. pretrain, once per seed 0, 1, 2; rerunning the command resumes
torchrun --nproc_per_node 4 scripts/train.py --ego4d data/ego4d --kinetics data/kinetics700 \
    --alpha-ckpt ALPHA_CKPT.pth --seed 0 --out runs/seed0
```

Objective ablations: `--set lambda_stab=0`, `--set lambda_fact=0`, `--set lambda_st=0` (no state negatives), or
`--set lambda_ent_start=0 lambda_ent_end=0`.

## Evaluation

```bash
CKPT="--alpha-ckpt ALPHA_CKPT.pth --ckpt runs/seed0/final.pt runs/seed1/final.pt runs/seed2/final.pt"

# Kubric-IDState: generate it first (datasets/kubric_idstate/README.md), then cache its tracks
python scripts/extract_tracks.py $ES --clips "data/kubric_idstate/videos/*"
python scripts/extract_tracks.py $ES --clips "data/kubric_idstate/factorial/*/*"
python scripts/eval_kubric.py --root data/kubric_idstate $CKPT --out results/kubric.json

# Downstream readouts
python scripts/eval_downstream.py --task points --root data/tapvid_davis $CKPT --out results/points.json
python scripts/eval_downstream.py --task depth --root data/waymo $CKPT --out results/depth.json
python scripts/eval_downstream.py --task assoc --root data/ovis data/burst $CKPT --out results/assoc.json
```

The downstream script reads a simple per-clip layout documented at the top of the file; converters from the original
dataset releases are not included.

## Scope

Values stated in the paper are marked `[paper]` in the code; values it leaves open are marked `[choice]` or
`[convention]`. Not included: pretrained TCOC checkpoints, the PHE, FDTA and EntitySAM-token baselines, the other
downstream representations, and the five component ablations and the no-canonical-negative ablation.

## Tests

```bash
python -m pytest
```
