"""Check TCOC.forward against a slow, loop-based transcription of the appendix equations.

The reference below shares no code with ``tcoc.losses``: it re-composes every frame with an
explicit softmax for every (b, z) pair instead of using the leave-one-out shortcut.
"""

import math
import random

import pytest
import torch

from tcoc.model import build_decode_plan
from test_tcoc import make_batch, make_model


def reference_losses(model, batch, plan, step):
    cfg = model.cfg
    a = model.canonical.frame_logits(batch["crops"])  # [G, 2, V, d]
    G, _, V, d = a.shape
    s = batch["crop_scores"]

    # Eq. app-frame-logits: unit RMS
    assert torch.allclose(a.pow(2).mean(-1), torch.ones(G, 2, V), atol=1e-3)

    # Eqs. app-view-aggregate, app-view-code
    abar = torch.zeros(G, 2, d)
    for i in range(G):
        for v in range(2):
            w = [math.exp(float(s[i, v, t]) / cfg.tau_s) for t in range(V)]
            abar[i, v] = sum(w[t] / sum(w) * a[i, v, t] for t in range(V))
    b = 2.0 * (abar >= 0).float() - 1

    # Eq. app-stability
    hinges = []
    for i in range(G):
        for v in range(2):
            opp = abar[i, 1 - v]
            for t in range(V):
                hinges.append(max(0.0, float(cfg.delta + (a[i, v, t] - opp).abs().max() - opp.abs().min())))
    L_stab = sum(hinges) / len(hinges)

    # Eq. app-entropy
    def h(p):
        return 0.0 if p <= 0 or p >= 1 else -p * math.log(p) - (1 - p) * math.log(1 - p)

    L_ent = 0.0
    for r in range(d):
        ps = [1 / (1 + math.exp(-2 * float(abar[i, v, r]) / cfg.tau_e)) for i in range(G) for v in range(2)]
        L_ent += (sum(map(h, ps)) / len(ps) - h(sum(ps) / len(ps))) / d

    # Decoder outputs for arbitrary (code, state) index pairs
    def z(c, k, t):
        return model.state(batch["state_rgb"][c, t][None], batch["state_masks"][c, k, t][None])[0]

    def dec(code, state):
        rgb, alpha = model.decoder(torch.cat([code, state])[None])
        return rgb[0], alpha[0]

    pairs = {}  # (c, t) -> {k: (g, code view)}
    for f, c, k, t, g, v in zip(*(getattr(plan, f"pair_{n}").tolist() for n in ("frame", "c", "k", "t", "code_g", "code_v"))):
        pairs.setdefault((c, t), {})[k] = (g, v)

    def energy(c, t, i, replacement=None):  # Eqs. app-composition, app-energy, app-alpha-target
        layers = {k: dec(b[g, v], z(c, k, t)) for k, (g, v) in pairs[(c, t)].items()}
        if replacement is not None:
            layers[i] = dec(*replacement)
        ks = sorted(layers)
        pi = torch.softmax(torch.stack([layers[k][1] for k in ks]), 0)
        xhat = sum(pi[n] * layers[k][0] for n, k in enumerate(ks))
        m = {k: batch["dec_masks"][c, k, t].float() for k in ks}
        y = m[i] / sum(m.values()).clamp_min(1)
        err = (batch["target_rgb"][c, t] - xhat).pow(2).sum(0) - cfg.lambda_alpha * y * pi[ks.index(i)].log()
        area = float(m[i].sum())
        return float((err * m[i]).sum()) / area, area

    track = {(int(c), int(k)): g for g, (c, k) in enumerate(zip(batch["track_clip"], batch["track_slot"]))}
    where = {g: ck for ck, g in track.items()}
    obs = list(zip(plan.obs_g.tolist(), plan.obs_v.tolist(), plan.obs_pair.tolist()))
    assert len(obs) == G * 2 * V
    E, S = [], []
    for g, v, p in obs:
        c, k = where[g]
        t = int(plan.pair_t[p])
        assert t in batch["view_frames"][g, v].tolist()
        assert pairs[(c, t)][k] == (g, 1 - v)  # opposite-view code only
        e, area = energy(c, t, k)
        E.append(e), S.append(area)
    L_rec = sum(e * w for e, w in zip(E, S)) / sum(S)

    def iou(m1, m2):
        return float((m1 * m2).sum() / torch.maximum(m1, m2).sum().clamp_min(1))

    masks, can, st = batch["state_masks"], [], []
    for o, g2, v2 in zip(plan.can_obs.tolist(), plan.can_code_g.tolist(), plan.can_code_v.tolist()):
        g, v, p = obs[o]
        (c, k), t = where[g], int(plan.pair_t[p])
        assert g2 != g and where[g2][0] == c and iou(masks[c, k, t], masks[c, where[g2][1], t]) < cfg.tau_can
        can.append(max(0.0, cfg.gamma_can + E[o] - energy(c, t, k, (b[g2, v2], z(c, k, t)))[0]))
    for o, zp in zip(plan.st_obs.tolist(), plan.st_zpair.tolist()):
        g, v, p = obs[o]
        (c, k), t, u = where[g], int(plan.pair_t[p]), int(plan.pair_t[zp])
        assert u != t and int(plan.pair_k[zp]) == k and iou(masks[c, k, t], masks[c, k, u]) < cfg.tau_st
        st.append(max(0.0, cfg.gamma_st + E[o] - energy(c, t, k, (b[g, 1 - v], z(c, k, u)))[0]))
    L_can, L_state = sum(can) / len(can), sum(st) / len(st)
    L_fact = L_can + cfg.lambda_st * L_state
    lam = 0.3 - 0.2 * min(step, 2000) / 2000  # Eq. app-entropy-schedule
    return {
        "L_rec": L_rec, "L_can": L_can, "L_state": L_state, "L_fact": L_fact, "L_stab": L_stab, "L_ent": L_ent,
        "loss": L_rec + cfg.lambda_fact * L_fact + cfg.lambda_stab * L_stab + lam * L_ent,
    }


@pytest.mark.parametrize("seed,step", [(0, 0), (1, 700), (2, 5000)])
def test_forward_matches_manuscript_equations(seed, step):
    torch.manual_seed(seed)
    model, batch = make_model(), make_batch(C=2, K=3, seed=seed)
    with torch.no_grad():
        out = model(batch, step=step, rng=random.Random(seed))
        ref = reference_losses(model, batch, build_decode_plan(batch, model.cfg, random.Random(seed)), step)
    for name, value in ref.items():
        assert float(out[name]) == pytest.approx(value, rel=1e-3, abs=1e-4), name
