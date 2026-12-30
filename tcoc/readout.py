"""Readouts and probes on frozen features, with the manuscript's hyperparameter search."""

from __future__ import annotations

import itertools

import torch
from torch import nn

GRID = {"lr": (1e-5, 3e-5, 1e-4, 3e-4, 1e-3), "weight_decay": (0.0, 1e-5, 1e-4, 1e-3), "dropout": (0.0, 0.1, 0.3)}  # [paper]
BATCH, EPOCHS, PATIENCE = 128, 100, 10  # [paper]


def two_layer(in_dim: int, out_dim: int, dropout: float, hidden: int = 256) -> nn.Module:
    """[choice] hidden width; the manuscript only states two layers."""
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))


def fit_readout(in_dim, out_dim, train, loss_fn, dev_metric, dev_loss, seed=0, grid=None):
    """Select over the grid by development metric (higher is better), then by lower development loss.

    train: tensors with a common first dimension, inputs first; loss_fn(prediction, *targets).
    dev_metric(model) and dev_loss(model) return floats.
    """
    grid = grid or GRID
    best_key, best, best_hp = None, None, None
    for values in itertools.product(*grid.values()):
        hp = dict(zip(grid, values))
        torch.manual_seed(seed)
        model = two_layer(in_dim, out_dim, hp["dropout"]).to(train[0].device)
        opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        run_key, stale = None, 0
        for _ in range(EPOCHS):
            model.train()
            for idx in torch.randperm(len(train[0]), device=train[0].device).split(BATCH):
                x, *y = (t[idx] for t in train)
                loss = loss_fn(model(x), *y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                key = (dev_metric(model), -dev_loss(model))
            improved = run_key is None or key[0] > run_key[0]
            if best_key is None or key > best_key:
                best_key, best_hp = key, hp
                best = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if improved:
                run_key, stale = key, 0
            else:
                stale += 1
                if stale == PATIENCE:
                    break
    model = two_layer(in_dim, out_dim, 0.0).to(train[0].device)
    model.load_state_dict(best)
    return model.eval(), best_hp
