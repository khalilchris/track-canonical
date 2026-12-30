"""Run EntitySAM and cache its tracks. EntitySAM is not part of this repository:

    git clone https://github.com/ymq2017/entitysam      # follow its installation instructions
    # checkpoint: https://huggingface.co/mqye/entitysam

Pretraining clips from raw videos (needs ffmpeg); clips without an eligible track are not written:
    python scripts/extract_tracks.py --entitysam ../entitysam --ckpt CKPT --videos ego4d.txt --out data/ego4d
Existing frame directories (Kubric-IDState, downstream data); writes tracks.npz next to the frames:
    python scripts/extract_tracks.py --entitysam ../entitysam --ckpt CKPT --clips "data/kubric_idstate/videos/*"
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcoc.tracks import frame_paths, retain_tracks, save_tracks  # noqa: E402


def load_entitysam(args):
    sys.path.insert(0, os.path.abspath(args.entitysam))
    from sam2.build_sam import build_sam2_video_query_iou_predictor

    return build_sam2_video_query_iou_predictor(args.model_cfg, args.ckpt, mask_decoder_depth=args.mask_decoder_depth)


@torch.inference_mode()
def run_entitysam(predictor, frame_dir: Path):
    """frame_dir: 00000.jpg, 00001.jpg, ... Returns masks [Q, T, H, W] bool and scores [Q, T]."""
    names = sorted(frame_dir.glob("*.jpg"))
    W, H = Image.open(names[0]).size
    pad = 3  # EntitySAM's evaluation repeats the first frame three times as warm-up
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(video_path=str(frame_dir), progress_order=[0] * pad + list(range(len(names))))
        predictor.reset_state(state)
        masks, scores = [], []
        # yields (frame_idx, obj_ids, mask logits [Q, 1, h, w], predicted IoU * entity score [Q], ...)
        for i, out in enumerate(predictor.propagate_in_video(state, start_frame_idx=0)):
            if i < pad:
                continue
            logits = F.interpolate(out[2].float(), (H, W), mode="bilinear", align_corners=False)
            masks.append((logits[:, 0] > 0).cpu().numpy())
            scores.append(out[3].float().cpu().numpy())
    if len(masks) != len(names):
        raise RuntimeError(f"EntitySAM returned {len(masks)} of {len(names)} frames for {frame_dir}")
    return np.stack(masks, 1), np.stack(scores, 1)


def decode_clip(video: str, out: Path, args, rng) -> bool:
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video],
                           capture_output=True, text=True, check=True)
    span = args.num_frames / args.fps
    duration = float(probe.stdout)
    if duration < span:
        return False
    s = args.short_side
    subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{rng.uniform(0, duration - span):.3f}", "-i", video,
                    "-vf", f"fps={args.fps},scale='if(gt(iw,ih),-2,{s})':'if(gt(iw,ih),{s},-2)'",
                    "-frames:v", str(args.num_frames), "-q:v", "2", "-start_number", "0", str(out / "%05d.jpg")], check=True)
    return len(list(out.glob("*.jpg"))) == args.num_frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entitysam", required=True, help="path of the EntitySAM checkout")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-cfg", default="configs/sam2.1_hiera_l.yaml")
    ap.add_argument("--mask-decoder-depth", type=int, default=8, help="8 for ViT-L, 4 for ViT-S")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--videos", help="text file with one video path per line")
    src.add_argument("--clips", help="glob of existing frame directories")
    ap.add_argument("--out", type=Path, help="output root for --videos")
    ap.add_argument("--clips-per-video", type=int, default=1)
    ap.add_argument("--num-frames", type=int, default=16)  # [paper]
    ap.add_argument("--fps", type=float, default=8.0)  # [choice] frame rate is not stated
    ap.add_argument("--short-side", type=int, default=480)  # [choice]
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n")
    args = ap.parse_args()
    if args.videos and not args.out:
        ap.error("--videos needs --out")
    i, n = map(int, args.shard.split("/"))
    predictor, failed = load_entitysam(args), 0

    if args.clips:
        for clip in sorted(map(Path, glob.glob(args.clips)))[i::n]:
            frames = frame_paths(clip)
            if not frames or (clip / "tracks.npz").exists():
                continue
            with tempfile.TemporaryDirectory() as tmp:
                for t, p in enumerate(frames):
                    Image.open(p).convert("RGB").save(Path(tmp) / f"{t:05d}.jpg", quality=95)
                masks, scores = run_entitysam(predictor, Path(tmp))
            keep = np.flatnonzero(masks.any((1, 2, 3)))
            save_tracks(clip / "tracks.npz", masks[keep], scores[keep], keep)
        return

    videos = [v for v in Path(args.videos).read_text().splitlines() if v.strip()]
    for j, video in list(enumerate(videos))[i::n]:
        for c in range(args.clips_per_video):
            name = f"{Path(video).stem}_{hashlib.sha1(video.encode()).hexdigest()[:8]}_{c:03d}"
            out = args.out / name
            if out.exists():
                continue
            args.out.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix=f".{name}_", dir=args.out))
            try:
                if decode_clip(video, tmp, args, np.random.default_rng([args.seed, j, c])):
                    masks, scores = run_entitysam(predictor, tmp)
                    keep = retain_tracks(masks, scores, np.arange(len(masks)))
                    if len(keep):
                        save_tracks(tmp / "tracks.npz", masks[keep], scores[keep], keep)
                        tmp.chmod(0o755)
                        os.rename(tmp, out)
            except subprocess.CalledProcessError as e:
                failed += 1
                print(f"[skip] {video}: {e}", flush=True)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    if failed:
        print(f"{failed} clips could not be decoded")


if __name__ == "__main__":
    main()
