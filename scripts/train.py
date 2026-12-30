"""TCOC representation pretraining (manuscript Appendix "Representation Pretraining").

    torchrun --nproc_per_node 4 scripts/train.py --ego4d data/ego4d --kinetics data/kinetics700 \\
        --alpha-ckpt clip_l14_grit20m_fultune_2xe.pth --out runs/seed0 --seed 0

Reruns resume from <out>/last.pt. Objective ablations: --set lambda_stab=0, --set lambda_fact=0,
--set lambda_st=0, --set lambda_ent_start=0 lambda_ent_end=0.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcoc.checkpoint import build_model, load_weights, save_checkpoint  # noqa: E402
from tcoc.config import TCOCConfig  # noqa: E402
from tcoc.data import BalancedSampler, ClipDataset, collate  # noqa: E402

LR_BACKBONE, LR_SCRATCH = (1e-5, 1e-7), (1e-4, 1e-6)  # [paper] (peak, final)
CLIPS_PER_DATASET = 4  # [paper] per global batch


def learning_rate(step: int, total: int, warmup: int, peak: float, final: float) -> float:
    """Linear warm-up, then cosine decay to the final rate."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - 1 - warmup)
    return final + (peak - final) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def parse_config(pairs) -> TCOCConfig:
    types = {f.name: type(f.default) for f in fields(TCOCConfig)}
    values = dict(p.split("=", 1) for p in pairs)
    unknown = set(values) - set(types)
    if unknown:
        raise SystemExit(f"unknown configuration fields: {sorted(unknown)}")
    return TCOCConfig(**{k: types[k](v) for k, v in values.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ego4d", required=True)
    ap.add_argument("--kinetics", required=True)
    ap.add_argument("--alpha-ckpt", required=True, help="AlphaCLIP ViT-L/14 visual checkpoint")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--warmup", type=int, default=5_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=5_000)
    ap.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE", help="override TCOCConfig fields")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("training needs an NVIDIA GPU")

    world, rank, local = (int(os.environ.get(k, d)) for k, d in (("WORLD_SIZE", 1), ("RANK", 0), ("LOCAL_RANK", 0)))
    if world > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local)
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)

    cfg = parse_config(args.set)
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        model = build_model(cfg, args.alpha_ckpt)  # first process fills the download caches
    if world > 1:
        dist.barrier()
    if rank != 0:
        model = build_model(cfg, args.alpha_ckpt)
    model.cuda().train()
    opt = torch.optim.Adam(model.param_groups(LR_BACKBONE[0], LR_SCRATCH[0]), betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    scaler = torch.amp.GradScaler("cuda")

    start, last = 0, args.out / "last.pt"
    if last.exists():
        ckpt = torch.load(last, map_location="cpu", weights_only=True)
        if ckpt["seed"] != args.seed or TCOCConfig(**ckpt["cfg"]) != cfg:
            raise SystemExit(f"{last} was written with a different seed or configuration; use another --out")
        load_weights(model, ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"]), scaler.load_state_dict(ckpt["scaler"])
        start = ckpt["step"]
        if rank == 0:
            print(f"resuming at step {start}")

    data = ClipDataset([args.ego4d, args.kinetics], cfg, args.seed)
    sampler = BalancedSampler([len(c) for c in data.clips], CLIPS_PER_DATASET, args.steps, args.seed, start, rank, world)
    loader = DataLoader(data, batch_sampler=sampler, collate_fn=collate, num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0)
    net = DistributedDataParallel(model, device_ids=[local]) if world > 1 else model
    trainable = [p for p in model.parameters() if p.requires_grad]

    for step, batch in enumerate(loader, start):
        for group, (peak, final) in zip(opt.param_groups, (LR_BACKBONE, LR_SCRATCH)):
            group["lr"] = learning_rate(step, args.steps, args.warmup, peak, final)
        batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(batch, step=step, sync_entropy=world > 1, rng=random.Random(f"{args.seed}-{step}-{rank}"))
        opt.zero_grad(set_to_none=True)
        scaler.scale(out["loss"]).backward()
        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()

        done = step + 1
        if rank == 0 and (step % args.log_every == 0 or done == args.steps):
            row = {"step": step, "lr": opt.param_groups[1]["lr"], "grad_norm": float(grad_norm),
                   **{k: float(v) for k, v in out.items()}}
            print(" ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)
            with open(args.out / "log.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
        if rank == 0 and (done % args.save_every == 0 or done == args.steps):
            save_checkpoint(last, model, done, args.seed, optimizer=opt.state_dict(), scaler=scaler.state_dict())
            if done == args.steps:
                save_checkpoint(args.out / "final.pt", model, done, args.seed)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
