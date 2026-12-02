import random

import torch

from tcoc import TCOC, TCOCConfig, build_decode_plan
from tcoc.losses import entropy_loss, leave_one_out, stability_loss, swapped_energy
from tcoc.models import quantize
from tcoc.models.backbones import StubCanonicalBackbone, StubStateBackbone


# --------------------------------------------------------------------------- #
def test_leave_one_out_matches_full_softmax_composition():
    torch.manual_seed(0)
    O, S, h = 5, 4, 6
    logits = torch.randn(O, S, h, h)
    rgb = torch.randn(O, S, 3, h, h)
    valid = torch.ones(O, S, dtype=torch.bool)
    valid[0, 2:] = False  # frame with only 2 slots
    valid[1, 1:] = False  # frame with a single slot
    slot = torch.tensor([1, 0, 3, 2, 0])
    new_rgb, new_logit = torch.randn(O, 3, h, h), torch.randn(O, h, h)
    target = torch.randn(O, 3, h, h)
    omega = (torch.rand(O, h, h) > 0.3).float()
    y = omega * 0.7

    L, M, ho = leave_one_out(logits, rgb, valid, slot)
    E = swapped_energy(L, M, ho, new_rgb, new_logit, target, omega, y, lambda_alpha=1.0)

    for o in range(O):
        lg, rg = logits[o].clone(), rgb[o].clone()
        lg[slot[o]], rg[slot[o]] = new_logit[o], new_rgb[o]
        lg[~valid[o]] = float("-inf")
        pi = torch.softmax(lg, 0)
        x_hat = (pi.unsqueeze(1) * torch.nan_to_num(rg * valid[o, :, None, None, None])).sum(0)
        per = (target[o] - x_hat).pow(2).sum(0) - y[o] * torch.log(pi[slot[o]])
        ref = (per * omega[o]).sum() / omega[o].sum()
        assert torch.allclose(E[o], ref, atol=1e-5), (o, E[o], ref)


def test_leave_one_out_gradients_are_finite_for_single_slot_frames():
    logits = torch.randn(2, 3, 4, 4, requires_grad=True)
    rgb = torch.randn(2, 3, 3, 4, 4, requires_grad=True)
    valid = torch.tensor([[True, False, False], [True, True, False]])
    L, M, ho = leave_one_out(logits, rgb, valid, torch.tensor([0, 1]))
    E = swapped_energy(
        L, M, ho, torch.randn(2, 3, 4, 4), torch.randn(2, 4, 4), torch.randn(2, 3, 4, 4),
        torch.ones(2, 4, 4), torch.ones(2, 4, 4), 1.0,
    )
    E.sum().backward()
    assert torch.isfinite(logits.grad).all() and torch.isfinite(rgb.grad).all()


def test_zero_stability_loss_implies_equal_codes():
    torch.manual_seed(0)
    d, delta = 16, 0.1
    center = torch.sign(torch.randn(d)) * 1.0
    a = center + 0.3 * (torch.rand(1, 2, 4, d) - 0.5)  # all frames well inside the orthant
    abar = a.mean(2)
    assert stability_loss(a, abar, delta) == 0
    b, _ = quantize(abar)
    assert torch.equal(b[:, 0], b[:, 1])

    a_bad = a.clone()
    a_bad[0, 0, :, 0] *= -1  # flip one bit in view 1
    assert stability_loss(a_bad, a_bad.mean(2), delta) > 0


def test_entropy_penalizes_collapse():
    collapsed = torch.ones(32, 2, 16)
    balanced = torch.sign(torch.randn(32, 2, 16))
    assert entropy_loss(collapsed, 0.01) > entropy_loss(balanced, 0.01)


def test_straight_through_passes_gradient():
    abar = torch.randn(3, 16, requires_grad=True)
    b, b_st = quantize(abar)
    assert torch.equal(b_st.detach(), b)
    b_st.sum().backward()
    assert torch.allclose(abar.grad, torch.ones_like(abar))


# --------------------------------------------------------------------------- #
def make_batch(C=2, K=3, T=16, V=4, crop=56, state=56, h=16, seed=0):
    """Synthetic batch: moving rectangles, every track visible in all frames."""
    g = torch.Generator().manual_seed(seed)
    masks = torch.zeros(C, K, T, state, state)
    for c in range(C):
        for k in range(K):
            x0, y0 = torch.randint(0, state // 2, (2,), generator=g).tolist()
            for t in range(T):
                x = (x0 + 2 * t * (k + 1)) % (state // 2)
                masks[c, k, t, y0 : y0 + state // 3, x : x + state // 3] = 1
    dec_masks = (torch.nn.functional.interpolate(masks.flatten(0, 1), size=(h, h), mode="area") > 0.5).view(C, K, T, h, h)

    G = C * K
    frames8 = torch.linspace(0, T - 1, 8).round().long()
    view_frames = torch.stack([frames8[0::2], frames8[1::2]]).expand(G, 2, V).clone()
    return {
        "crops": torch.randn(G, 2, V, 3, crop, crop, generator=g),
        "crop_scores": torch.rand(G, 2, V, generator=g) * 0.3 + 0.7,
        "view_frames": view_frames,
        "track_clip": torch.arange(C).repeat_interleave(K),
        "track_slot": torch.arange(K).repeat(C),
        "visible": torch.ones(C, K, T, dtype=torch.bool),
        "state_rgb": torch.randn(C, T, 3, state, state, generator=g),
        "state_masks": masks,
        "target_rgb": torch.rand(C, T, 3, h, h, generator=g) * 2 - 1,
        "dec_masks": dec_masks,
    }


def make_model(h=16):
    cfg = TCOCConfig(d_st=32, head_hidden=64, dec_size=h, dec_broadcast=4, dec_channels=16)
    return TCOC(StubCanonicalBackbone(), StubStateBackbone(), cfg)


def test_decode_plan_uses_opposite_view_codes():
    batch = make_batch()
    plan = build_decode_plan(batch, make_model().cfg, random.Random(0))
    # Factual code of every observation comes from the opposite view of the same track.
    assert torch.equal(plan.pair_code_g[plan.obs_pair], plan.obs_g)
    assert torch.equal(plan.pair_code_v[plan.obs_pair], 1 - plan.obs_v)
    # Canonical negatives come from other tracks.
    assert (plan.can_code_g != plan.obs_g[plan.can_obs]).all()
    # State negatives use another frame of the same track.
    assert (plan.st_zpair != plan.obs_pair[plan.st_obs]).all()
    assert torch.equal(plan.pair_k[plan.st_zpair], plan.pair_k[plan.obs_pair[plan.st_obs]])
    assert len(plan.can_obs) > 0 and len(plan.st_obs) > 0


def test_forward_backward():
    torch.manual_seed(0)
    model = make_model()
    out = model(make_batch(), step=0, rng=random.Random(0))
    for k in ("loss", "L_rec", "L_fact", "L_stab", "L_ent"):
        assert torch.isfinite(out[k]), k
    out["loss"].backward()
    assert model.decoder.net[-1].weight.grad is not None
    assert model.canonical.head[0].weight.grad.abs().sum() > 0
    assert model.state.head[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.state.backbone.parameters())


def test_short_overfit_reduces_loss():
    torch.manual_seed(0)
    model = make_model()
    batch = make_batch()
    opt = torch.optim.Adam([g for pg in model.param_groups(1e-3, 1e-3) for g in pg["params"]], lr=1e-3)
    losses = []
    for step in range(60):
        out = model(batch, step=step, rng=random.Random(step))
        opt.zero_grad()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(out["L_rec"].item())
    assert losses[-1] < losses[0]
