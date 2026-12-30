"""Evaluate frozen checkpoints on Kubric-IDState (manuscript Sec. "Properties of the Learned Representation").

    python scripts/eval_kubric.py --root data/kubric_idstate --alpha-ckpt ALPHA.pth \\
        --ckpt runs/seed0/final.pt runs/seed1/final.pt runs/seed2/final.pt --out results/kubric.json

Needs datasets/kubric_idstate output (including protocols/) and, unless --masks gt, tracks.npz in every clip
directory from scripts/extract_tracks.py --clips. Reports mean and standard deviation over checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcoc.checkpoint import load_model  # noqa: E402
from tcoc.features import Encoder, kubric_clip  # noqa: E402
from tcoc.metrics import code_metrics, macro_average, r2, stability_satisfaction, tie_aware_recall  # noqa: E402
from tcoc.readout import fit_readout  # noqa: E402
from tcoc.tracks import load_frame, resize, resize_mask, to_tensor  # noqa: E402

FRAGMENT = 8


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


class Evaluator:
    def __init__(self, root: Path, encoder: Encoder, mask_source: str):
        self.root, self.enc, self.mask_source = root, encoder, mask_source
        self.clip = lru_cache(maxsize=40)(lambda c: kubric_clip(root / c, mask_source))
        self.codes, self.states, self.slots = {}, {}, {}

    def code(self, f) -> dict:
        key = (f["clip"], f["slot"], tuple(f["frames"]))
        if key not in self.codes:
            clip = self.clip(f["clip"])
            self.slots[key[:2]] = clip.fallback[f["slot"]]
            out = self.enc.canonical(clip, clip.slot_track[f["slot"]], f["frames"])
            if out is None:  # supplied track absent throughout the fragment: use the simulator mask
                self.slots[key[:2]] = True
                gt = kubric_clip(self.root / f["clip"], "gt")
                out = self.enc.canonical(gt, f["slot"], f["frames"])
            self.codes[key] = out
        return self.codes[key]

    def pooled_state(self, f) -> np.ndarray:
        key = (f["clip"], f["slot"], tuple(f["frames"]))
        if key not in self.states:
            clip = self.clip(f["clip"])
            self.states[key] = self.enc.pooled_state(clip, clip.slot_track[f["slot"]], f["frames"])
        return self.states[key]

    # ------------------------------------------------------------ retrieval
    def within_track(self, rows) -> dict:
        out = []
        for r in rows:
            q, pos = self.code(r["query"]), self.code(r["gallery"][r["positive"]])
            z, zq = np.stack([self.pooled_state(g) for g in r["gallery"]]), self.pooled_state(r["query"])
            cos = (z @ zq) / (np.linalg.norm(z, axis=1) * np.linalg.norm(zq) + 1e-12)
            out.append({"video": r["query"]["clip"], **code_metrics(q["b"], [self.code(g)["b"] for g in r["gallery"]], r["positive"]),
                        "stabsat": stability_satisfaction(q["a"], q["abar"], pos["a"], pos["abar"]),
                        "track_id_from_z_r1": tie_aware_recall(cos, r["positive"])})
        return macro_average(out, "video")

    def cross_rendering(self, rows) -> dict:
        out = [{"video": r["query"]["clip"],
                "r1": code_metrics(self.code(r["query"])["b"], [self.code(g)["b"] for g in r["gallery"]], r["positive"])["r1"]}
               for r in rows]
        return macro_average(out, "video")

    # ------------------------------------------------------------ leakage probes
    def probes(self, attributes) -> dict:
        data = {}
        for split in ("probe_train", "val", "test"):
            with np.load(self.root / "protocols" / f"probe_{split}.npz") as p:
                frags = [{"clip": c, "slot": int(s), "frames": f.tolist()} for c, s, f in zip(p["clip"], p["slot"], p["frames"])]
                data[split] = {"q": p["target"].astype(np.float32), "z": np.stack([self.pooled_state(f) for f in frags]),
                               "b": np.stack([self.code(f)["b"] for f in frags])}
        out = {}
        for name in ("z", "b"):
            t = {s: [torch.from_numpy(d[name]).float().to(self.enc.device), torch.from_numpy(d["q"]).to(self.enc.device)]
                 for s, d in data.items()}
            (xv, qv), (xt, qt) = t["val"], t["test"]
            probe, hp = fit_readout(xv.shape[1], qv.shape[1], t["probe_train"], F.mse_loss,
                                    lambda m: r2(qv.cpu().numpy(), m(xv).cpu().numpy()), lambda m: float(F.mse_loss(m(xv), qv)))
            with torch.no_grad():
                pred, target = probe(xt).cpu().numpy(), qt.cpu().numpy()
            out[f"state_from_{name}_r2"] = r2(target, pred)
            out.update({f"state_from_{name}_r2/{a}": r2(target[:, i:j], pred[:, i:j]) for a, (i, j) in attributes.items()})
            print(f"probe on {name}: selected {hp}", flush=True)
        return out

    # ------------------------------------------------------------ recomposition
    @torch.no_grad()
    def compose(self, clip, track: int, t: int, b: np.ndarray):
        """Decode frame t with the code of `track` replaced by b (Eq. app-composition).

        Other tracks keep their factual pair; their code comes from up to eight evenly spaced other frames.
        """
        dev, tracks = self.enc.device, [i for i in range(len(clip.masks)) if i == track or clip.masks[i, t].any()]
        codes, states = [], []
        for i in tracks:
            if i == track:
                codes.append(b)
            else:
                seen = np.flatnonzero(clip.masks[i].any((-2, -1)))
                other = seen[seen != t] if len(seen) > 1 else seen
                pick = other[np.unique(np.linspace(0, len(other) - 1, FRAGMENT).round().astype(int))]
                key = (str(clip.path), i, t)
                if key not in self.codes:
                    self.codes[key] = self.enc.canonical(clip, i, pick.tolist())
                codes.append(self.codes[key]["b"])
            states.append(self.enc.state(clip, i, [t])[0])
        rgb, alpha = self.enc.model.decode(torch.from_numpy(np.stack(codes)).to(dev), torch.from_numpy(np.stack(states)).to(dev))
        pi = alpha.softmax(0)
        return (pi[:, None] * rgb).sum(0).clamp(-1, 1), pi.argmax(0) == tracks.index(track)

    def recomposition(self, rows, lpips_net) -> dict:
        """Evaluated at decoder resolution; LPIPS inputs are upsampled to 224. [choice]"""
        dev, size = self.enc.device, self.enc.cfg.dec_size
        up = lambda x: F.interpolate(x, (224, 224), mode="bilinear", align_corners=False)  # noqa: E731
        swapped, factual = [], []
        for r in rows:
            clip, slot, t = self.clip(r["state"]["clip"]), r["state"]["slot"], r["state"]["frame"]
            track = clip.slot_track[slot]
            candidates = torch.stack([resize(to_tensor(load_frame(self.root / c / f"rgb_{t:02d}.png")), size) * 2 - 1
                                      for c in r["candidates"]]).to(dev)
            seen = [u for u in np.flatnonzero(clip.gt[slot].any((-2, -1))) if u != t][:FRAGMENT]
            own = {"clip": r["state"]["clip"], "slot": slot, "frames": [int(u) for u in seen]}
            for rows_out, fragment, target in ((swapped, r["source"], r["target"]), (factual, own, 0)):
                image, mask = self.compose(clip, track, t, self.code(fragment)["b"])
                seg = np.asarray(Image.open(self.root / r["candidates"][target] / f"seg_{t:02d}.png"))
                gt = resize_mask(seg == slot + 1, size).to(dev)
                with torch.no_grad():
                    d = lpips_net(up(image[None]).expand(len(candidates), -1, -1, -1), up(candidates))[:, 0]
                union = up((mask | gt).float()[None, None])[0, 0]
                iou = float((mask & gt).sum() / (mask | gt).sum().clamp_min(1))
                hit = tie_aware_recall(-d.mean((-2, -1)).cpu().numpy(), target)
                rows_out.append({"video": r["state"]["clip"], "source_r1": hit, "state_miou": iou, "joint": hit * (iou >= 0.5),
                                 "object_lpips": float((d[target] * union).sum() / union.sum().clamp_min(1e-6))})
        return {"swapped": macro_average(swapped, "video"), "correct_pair": macro_average(factual, "video")}


def summarize(runs: list[dict]) -> dict:
    return {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else None,
                "runs": [r[k] for r in runs]} for k in runs[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ckpt", nargs="+", required=True, help="one checkpoint per encoder seed")
    ap.add_argument("--alpha-ckpt", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--masks", choices=["entitysam", "gt"], default="entitysam")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--tasks", nargs="+", default=["within", "cross", "leakage", "recomposition"],
                    choices=["within", "cross", "leakage", "recomposition"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    protocols = args.root / "protocols"
    rows = {}
    for n, needed in (("within_track", {"within", "leakage"}), ("cross_rendering", {"cross"}), ("recomposition", {"recomposition"})):
        rows[n] = [r for r in read_jsonl(protocols / f"{n}.jsonl") if r["split"] == args.split]
        if needed & set(args.tasks) and not rows[n]:
            raise SystemExit(f"protocols/{n}.jsonl has no {args.split} queries")
    if "leakage" in args.tasks and args.split != "test":
        raise SystemExit("leakage probes are selected on val and can only be reported on test")
    if "recomposition" in args.tasks:
        import lpips
        lpips_net = lpips.LPIPS(net="alex", spatial=True).to(args.device).eval()  # [choice] AlexNet variant

    runs = []
    for path in args.ckpt:
        ev = Evaluator(args.root, Encoder(load_model(path, args.alpha_ckpt, args.device), args.device), args.masks)
        res = {}
        if {"within", "leakage"} & set(args.tasks):
            within = ev.within_track(rows["within_track"])
            res["leakage/track_id_from_z_r1"] = within.pop("track_id_from_z_r1")
            res.update({f"within/{k}": v for k, v in within.items()})
        if "cross" in args.tasks:
            res["cross/r1"] = ev.cross_rendering(rows["cross_rendering"])["r1"]
        if "leakage" in args.tasks:
            attributes = json.loads((protocols / "normalization.json").read_text())["attributes"]
            res.update({f"leakage/{k}": v for k, v in ev.probes(attributes).items()})
        if "recomposition" in args.tasks:
            for kind, m in ev.recomposition(rows["recomposition"], lpips_net).items():
                res.update({f"recomposition/{kind}/{k}": v for k, v in m.items()})
        if ev.slots:
            res["gt_mask_fallback_rate"] = float(np.mean(list(ev.slots.values())))
        runs.append(res)
        print(path, json.dumps(res, indent=1), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"split": args.split, "masks": args.masks, "checkpoints": args.ckpt, "metrics": summarize(runs)}, indent=1))


if __name__ == "__main__":
    main()
