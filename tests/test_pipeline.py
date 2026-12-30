"""Data pipeline, schedule and metric tests. Nothing here trains or loads a pretrained network."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from tcoc.config import TCOCConfig  # noqa: E402
from tcoc.data import BalancedSampler, ClipDataset, collate  # noqa: E402
from tcoc.metrics import association_accuracy, average_jaccard, code_metrics, r2, stability_satisfaction, tie_aware_recall  # noqa: E402
from tcoc.model import build_decode_plan  # noqa: E402
from tcoc.tracks import canonical_crop, load_tracks, retain_tracks, save_tracks, select_observations  # noqa: E402


def write_clip(path, rng, n=3, T=16, H=48, W=64):
    path.mkdir(parents=True)
    for t in range(T):
        Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8)).save(path / f"{t:05d}.jpg")
    masks = np.zeros((n, T, H, W), bool)
    for i in range(n):
        for t in range(T):
            masks[i, t, 4 + 12 * i:14 + 12 * i, 2 * t:2 * t + 20] = True
    masks[0, 3] = False
    scores = rng.uniform(0.75, 1, (n, T)).astype(np.float32)
    save_tracks(path / "tracks.npz", masks, scores, np.arange(n))
    return masks, scores


def test_tracks_round_trip_and_filters(tmp_path):
    masks, scores = write_clip(tmp_path / "c", np.random.default_rng(0))
    m, s, q = load_tracks(tmp_path / "c" / "tracks.npz")
    assert (m == masks).all() and (s == scores).all()
    scores = np.full((4, 16), 0.9)
    masks = np.ones((4, 16, 4, 4), bool)
    scores[0] = 0.5  # low quality
    masks[1, :9] = False  # 7 observations
    scores[3] = 0.95
    assert retain_tracks(masks, scores, np.arange(4)).tolist() == [3, 2]
    valid, sc = np.ones(16, bool), np.zeros(16)
    sc[[1, 2]] = 1  # best of the first two groups; ties elsewhere go to the earlier frame
    assert select_observations(valid, sc).tolist() == [1, 2, 4, 6, 8, 10, 12, 14]


def test_canonical_crop_removes_background():
    frame, mask = np.full((20, 30, 3), 255, np.uint8), np.zeros((20, 30), bool)
    mask[5:10, 5:10] = mask[10:15, 10:15] = True
    x = canonical_crop(frame, mask, 32)
    assert x.shape == (3, 32, 32) and x[:, 4, 4].min() > 0.99 and x[:, 4, 28].max() < 0.01


def test_batches_match_the_model_contract(tmp_path):
    pytest.importorskip("torchvision")
    rng = np.random.default_rng(0)
    for i, n in enumerate((3, 2)):
        write_clip(tmp_path / "a" / str(i), rng, n)
    cfg = TCOCConfig(crop_size=56, state_size=56, dec_size=16)
    data = ClipDataset([tmp_path / "a"], cfg)
    batch = collate([data[(0, 0, 0)], data[(0, 1, 1)]])
    assert batch["crops"].shape == (5, 2, 4, 3, 56, 56) and batch["state_masks"].shape == (2, 3, 16, 56, 56)
    assert batch["track_clip"].tolist() == [0, 0, 0, 1, 1] and batch["track_slot"].tolist() == [0, 1, 2, 0, 1]
    assert not batch["visible"][1, 2].any()
    vf = batch["view_frames"]
    assert all(not set(v[0].tolist()) & set(v[1].tolist()) for v in vf)
    assert (vf[:, 0] < vf[:, 1]).all()  # alternating temporal order
    plan = build_decode_plan(batch, cfg)
    assert len(plan.obs_g) == 5 * 8
    again = data[(0, 0, 0)]
    assert torch.equal(again["crops"], batch["crops"][:3])  # augmentation depends only on (seed, root, draw)


def test_sampler_balance_resume_and_ranks():
    sizes = [10, 7]
    full = list(BalancedSampler(sizes, 4, 20, seed=1))
    assert all(sum(r == 0 for r, _, _ in b) == 4 and len(b) == 8 for b in full)
    for root, n in enumerate(sizes):
        stream = [i for b in full for r, i, _ in b if r == root]
        assert all(sorted(stream[e * n:(e + 1) * n]) == list(range(n)) for e in range(len(stream) // n))
    assert list(BalancedSampler(sizes, 4, 20, seed=1, start=13)) == full[13:]
    ranks = [list(BalancedSampler(sizes, 4, 20, seed=1, rank=r, world=4)) for r in range(4)]
    for s in range(20):
        assert sorted(x for r in ranks for x in r[s]) == sorted(full[s])


def test_schedule_and_overrides():
    from train import learning_rate, parse_config

    lr = lambda s: learning_rate(s, 200_000, 5_000, 1e-4, 1e-6)  # noqa: E731
    assert lr(0) == pytest.approx(2e-8) and lr(4_999) == lr(5_000) == pytest.approx(1e-4)
    assert lr(199_999) == pytest.approx(1e-6)
    cfg = parse_config(["lambda_stab=0", "d_st=64"])
    assert cfg.lambda_stab == 0.0 and cfg.d_st == 64 and cfg.lambda_fact == 0.5


def test_metrics():
    assert tie_aware_recall([1, 1, 0], 0) == 0.5 and tie_aware_recall([2, 1, 0], 1) == 0
    assert tie_aware_recall(np.zeros(32), 3) == 1 / 32
    q = np.ones(16)
    near, far = q.copy(), -q
    near[0] = -1
    m = code_metrics(q, [far, near], 1)
    assert m == {"r1": 1.0, "exact": 0.0, "bitflip": 1 / 16, "collision": 0.0}
    a = np.ones((8, 16))
    assert stability_satisfaction(a, a[0], a, a[0]) == 1 and stability_satisfaction(a, a[0], -a, -a[0]) == 0
    t = np.random.default_rng(0).normal(size=(100, 3))
    assert r2(t, t) == 1 and r2(t, np.tile(t.mean(0), (100, 1))) == pytest.approx(0)

    gt, vis, ev = np.zeros((2, 5, 2)), np.ones((2, 5), bool), np.ones((2, 5), bool)
    assert average_jaccard(gt, vis, gt, vis, ev) == 1
    assert average_jaccard(gt + [3, 0], vis, gt, vis, ev) == pytest.approx(3 / 5)  # within 4, 8 and 16 px
    pred, count = [0] * 16 + [1] * 16, {5: 16, 6: 16}
    good = [5] * 16 + [6] * 16
    swapped = [5] * 8 + [6] * 8 + [6] * 8 + [5] * 8
    assert association_accuracy(pred, good, np.ones(32), count) == pytest.approx(1)
    assert association_accuracy(pred, swapped, np.ones(32), count) == pytest.approx(8 / 24)


def test_association_ties_do_not_favor_the_correct_match(tmp_path):
    pytest.importorskip("scipy")
    from eval_downstream import Association

    class ConstantCode:
        def canonical(self, clip, track, frames):
            return {"b": np.ones(16, np.float32)}

    rng = np.random.default_rng(0)
    for i in range(12):
        masks, _ = write_clip(tmp_path / "test" / f"{i:02d}", rng, T=40, W=110)
        np.savez(tmp_path / "test" / f"{i:02d}" / "labels.npz", ids=(masks * np.arange(1, 4)[:, None, None, None]).max(0))
    videos = Association.load(tmp_path, "test", ConstantCode())
    assert Association.score(videos, lambda x: np.zeros(len(x))) < 0.9
    assert np.mean([Association.score([v], lambda x: v["same"]) for v in videos]) == pytest.approx(1)
