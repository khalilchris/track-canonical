"""Downstream readouts on frozen features (manuscript Sec. "Usability on Downstream Tasks").

    python scripts/eval_downstream.py --task points --root data/tapvid_davis --ckpt ... --alpha-ckpt ... --out ...
    python scripts/eval_downstream.py --task depth  --root data/waymo ...
    python scripts/eval_downstream.py --task assoc  --root data/ovis data/burst ...

Each root has train/, dev/ and test/ folders of clip directories: frames (*.jpg), tracks.npz from
scripts/extract_tracks.py --clips, and labels.npz with
  points: points [N, T, 2] (x, y in pixels), visible [N, T], query_frame [N]
  depth:  frame, x, y [M] integers and depth [M] in meters, for valid LiDAR pixels
  assoc:  ids [T, H, W], ground-truth identity per pixel (0 = none)
Converting the original datasets to this layout is not included.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcoc.checkpoint import load_model  # noqa: E402
from tcoc.features import Clip, Encoder  # noqa: E402
from tcoc.metrics import association_accuracy, average_jaccard, macro_average  # noqa: E402
from tcoc.readout import fit_readout  # noqa: E402
from tcoc.tracks import select_observations, valid_observations  # noqa: E402

FRAGMENT, MIN_GAP = 8, 16  # [paper]


def clips(root: Path, split: str):
    dirs = sorted(p.parent for p in (root / split).glob("*/labels.npz"))
    if not dirs:
        raise SystemExit(f"no labels.npz under {root / split}")
    for d in dirs:
        with np.load(d / "labels.npz") as f:
            yield Clip(d).use_entitysam(), dict(f)


def tensors(videos, keys, device):
    return [torch.from_numpy(np.concatenate([v[k] for v in videos])).float().to(device) for k in keys]


# -------------------------------------------------------------------- point tracking
class Points:
    """[q; b; z_tq; z_t] -> displacement (fraction of the frame) and visibility logit."""

    out_dim = 3

    @staticmethod
    def load(root, split, enc):
        out = []
        for clip, y in clips(root, split):
            H, W = clip.frames[0].shape[:2]
            T, scale, code, state = len(clip.frames), np.array([W, H]), {}, {}
            x, disp, vis, gt, start = [], [], [], [], []
            for p, v, tq in zip(y["points"], y["visible"].astype(bool), y["query_frame"].astype(int)):
                c, r = np.clip(p[tq].astype(int), 0, [W - 1, H - 1])
                hit = np.flatnonzero(clip.masks[:, tq, r, c]) if len(clip.masks) else []
                if not len(hit):
                    continue  # matched-query protocol: the query must lie on a supplied track
                i = hit[0]  # tracks are ordered by quality
                if i not in code:
                    sel = select_observations(valid_observations(clip.masks, clip.scores)[i], clip.scores[i], FRAGMENT)
                    code[i], state[i] = enc.canonical(clip, i, sel.tolist())["b"], enc.state(clip, i, list(range(T)))
                q = np.tile(np.concatenate([p[tq] / scale, code[i], state[i][tq]]), (T, 1))
                x.append(np.concatenate([q, state[i]], 1))
                disp.append((p - p[tq]) / scale), vis.append(v), gt.append(p / scale * 256), start.append(tq)
            if x:
                n = len(x)
                out.append({"x": np.concatenate(x), "disp": np.concatenate(disp), "vis": np.concatenate(vis).astype(np.float32),
                            "gt": np.stack(gt), "gt_vis": np.stack(vis), "eval": np.arange(T)[None] > np.array(start)[:, None],
                            "query": np.stack([g[s] for g, s in zip(gt, start)]), "n": n})
        return out

    keys = ("x", "disp", "vis")

    @staticmethod
    def loss(pred, disp, vis):
        reg = (F.smooth_l1_loss(pred[:, :2], disp, reduction="none", beta=0.01).sum(1) * vis).sum() / vis.sum().clamp_min(1)
        return reg + F.binary_cross_entropy_with_logits(pred[:, 2], vis)

    @staticmethod
    def score(videos, predict):
        rows = []
        for v in videos:
            p = predict(v["x"]).reshape(v["n"], -1, 3)
            rows.append(average_jaccard(v["query"][:, None] + p[..., :2] * 256, p[..., 2] > 0, v["gt"], v["gt_vis"], v["eval"]))
        return float(np.mean(rows))

    higher_is_better = True


# -------------------------------------------------------------------- object depth
class Depth:
    """[z_t; u; v] -> log depth."""

    out_dim, keys, higher_is_better = 1, ("x", "logd"), False

    @staticmethod
    def load(root, split, enc):
        out = []
        for clip, y in clips(root, split):
            H, W = clip.frames[0].shape[:2]
            x, d, obj = [], [], []
            for i in range(len(clip.masks)):
                inside = clip.masks[i, y["frame"], y["y"], y["x"]] & (y["depth"] > 0)
                frames = np.unique(y["frame"][inside])
                if not len(frames):
                    continue
                z = dict(zip(frames, enc.state(clip, i, frames.tolist())))
                uv = np.stack([(y["x"][inside] + 0.5) / W, (y["y"][inside] + 0.5) / H], 1)
                x.append(np.concatenate([np.stack([z[t] for t in y["frame"][inside]]), uv], 1))
                d.append(y["depth"][inside]), obj.append(i * len(clip.frames) + y["frame"][inside])
            if x:
                d = np.concatenate(d).astype(np.float32)
                out.append({"x": np.concatenate(x), "logd": np.log(d)[:, None], "d": d, "obj": np.concatenate(obj)})
        return out

    loss = staticmethod(F.l1_loss)

    @staticmethod
    def score(videos, predict):
        rows = []
        for n, v in enumerate(videos):
            err = np.abs(np.exp(predict(v["x"])[:, 0]) - v["d"]) / v["d"]
            rows += [{"video": n, "absrel": err[v["obj"] == o].mean()} for o in np.unique(v["obj"])]
        return macro_average(rows, "video")["absrel"]


# -------------------------------------------------------------------- fragment association
class Association:
    """[b1; b2; b1 * b2] -> same-object logit, then one-to-one Hungarian matching."""

    out_dim, keys, higher_is_better = 1, ("x", "same"), True

    @staticmethod
    def load(root, split, enc):
        out = []
        for clip, y in clips(root, split):
            ids, best = y["ids"], {}
            gt = {g: ids == g for g in np.unique(ids) if g != 0}
            for i, m in enumerate(clip.masks):  # one track per ground-truth identity
                iou = {g: (m & k).sum() / (m | k).sum() for g, k in gt.items()}
                g = max(iou, key=iou.get, default=None)
                if g is not None and iou[g] >= 0.5 and iou[g] > best.get(g, (0, None))[0]:
                    best[g] = (iou[g], i)
            valid, frags = valid_observations(clip.masks, clip.scores), []
            for g, (_, i) in sorted(best.items()):
                t = np.flatnonzero(valid[i])
                if len(t) >= 2 * FRAGMENT and t[-FRAGMENT] - t[FRAGMENT - 1] >= MIN_GAP:
                    a, b = t[:FRAGMENT], t[-FRAGMENT:]
                    k = gt[g]
                    frags.append({"gt": g, "code": [enc.canonical(clip, i, f.tolist())["b"] for f in (a, b)],
                                  "iou": [(clip.masks[i, f] & k[f]).sum((1, 2)) / (clip.masks[i, f] | k[f]).sum((1, 2)) for f in (a, b)],
                                  "count": int(k[np.r_[a, b]].any((1, 2)).sum())})
            if len(frags) < 2:
                continue  # association is only defined with at least two fragmented tracks
            n = len(frags)
            # Later fragments are shuffled: identical codes tie, and Hungarian matching resolves ties by position.
            order = np.random.default_rng(len(out)).permutation(n)
            b1, b2 = np.stack([f["code"][0] for f in frags]), np.stack([frags[i]["code"][1] for i in order])
            p, q = np.repeat(b1, n, 0), np.tile(b2, (n, 1))
            out.append({"x": np.concatenate([p, q, p * q], 1), "same": np.eye(n, dtype=np.float32)[:, order].reshape(-1, 1),
                        "frags": frags, "order": order})
        return out

    @staticmethod
    def loss(pred, same):
        return F.binary_cross_entropy_with_logits(pred, same)

    @staticmethod
    def score(videos, predict):
        rows = []
        for v in videos:
            frags, n = v["frags"], len(v["frags"])
            _, match = linear_sum_assignment(-predict(v["x"]).reshape(n, n))
            pred, gt, iou = [], [], []
            for i in range(n):
                for f, s in ((frags[i], 0), (frags[v["order"][match[i]]], 1)):
                    pred += [i] * FRAGMENT
                    gt += [f["gt"]] * FRAGMENT
                    iou += f["iou"][s].tolist()
            rows.append(association_accuracy(pred, gt, iou, {f["gt"]: f["count"] for f in frags}))
        return float(np.mean(rows))


TASKS = {"points": (Points, "aj"), "depth": (Depth, "absrel"), "assoc": (Association, "assa")}


def run(task, root, enc, device):
    data = {s: task.load(root, s, enc) for s in ("train", "dev", "test")}
    for s, d in data.items():
        if not d:
            raise SystemExit(f"{root / s} has no usable evaluation samples")
    train, dev = (tensors(data[s], task.keys, device) for s in ("train", "dev"))
    sign = 1 if task.higher_is_better else -1

    def predictor(model):
        def predict(x):
            with torch.no_grad():
                return model(torch.from_numpy(x).float().to(device)).cpu().numpy()
        return predict

    model, hp = fit_readout(train[0].shape[1], task.out_dim, train, task.loss,
                            lambda m: sign * task.score(data["dev"], predictor(m)), lambda m: float(task.loss(m(dev[0]), *dev[1:])))
    return task.score(data["test"], predictor(model)), hp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--root", type=Path, nargs="+", required=True, help="several roots are scored separately, then averaged")
    ap.add_argument("--ckpt", nargs="+", required=True, help="one checkpoint per encoder seed")
    ap.add_argument("--alpha-ckpt", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    task, metric = TASKS[args.task]
    runs = []
    for path in args.ckpt:
        enc, res = Encoder(load_model(path, args.alpha_ckpt, args.device), args.device), {}
        for root in args.root:
            res[root.name], hp = run(task, root, enc, args.device)
            print(f"{path} {root.name}: {metric}={res[root.name]:.4f} with {hp}", flush=True)
        runs.append({**res, "mean": float(np.mean(list(res.values())))})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"task": args.task, "metric": metric, "checkpoints": args.ckpt, "runs": runs,
                                    metric: float(np.mean([r["mean"] for r in runs]))}, indent=1))


if __name__ == "__main__":
    main()
