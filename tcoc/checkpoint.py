"""Model construction and checkpoints. Frozen AlphaCLIP weights are not stored."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import torch

from .config import TCOCConfig
from .model import TCOC
from .models.backbones import AlphaCLIPBackbone, DINOv2Backbone


def build_model(cfg: TCOCConfig, alpha_ckpt: str, pretrained: bool = True) -> TCOC:
    if not Path(alpha_ckpt).is_file():
        raise FileNotFoundError(f"AlphaCLIP checkpoint not found: {alpha_ckpt}")
    return TCOC(DINOv2Backbone("dinov2_vitb14", cfg.dino_trainable_blocks, pretrained=pretrained),
                AlphaCLIPBackbone("ViT-L/14", alpha_ckpt), cfg)


def model_state(model: TCOC) -> dict:
    return {k: v for k, v in model.state_dict().items() if not k.startswith("state.backbone.")}


def save_checkpoint(path, model: TCOC, step: int, seed: int, **extra) -> None:
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model_state(model), "cfg": asdict(model.cfg), "step": step, "seed": seed, **extra}, tmp)
    os.replace(tmp, path)


def load_weights(model: TCOC, state: dict) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("state.backbone.")]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")


def load_model(path, alpha_ckpt: str, device) -> TCOC:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(TCOCConfig(**ckpt["cfg"]), alpha_ckpt, pretrained=False)
    load_weights(model, ckpt["model"])
    return model.to(device).eval().requires_grad_(False)
