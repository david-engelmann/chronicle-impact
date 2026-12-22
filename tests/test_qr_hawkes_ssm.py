"""Tests for INV-02 (exact bilateral reflection equivariance) and INV-03 (logit masking)."""

from __future__ import annotations

import pytest
import torch

from chronicle_impact.models import (
    NUM_ACTIONS,
    NUM_SIDES,
    BookValidityMask,
    EventTarget,
    QRHawkesConfig,
    QRHawkesSSM,
    apply_validity_mask,
    build_hawkes_bank,
    compute_dislocation_and_anchor,
    gumbel_max_sample,
    reflect_event_target,
    selective_ssm_associative_scan,
    sequential_ssm_scan,
)


def _sample_inputs(seed: int = 7, batch: int = 3, seq_len: int = 16):
    gen = torch.Generator().manual_seed(seed)
    cfg = QRHawkesConfig()
    bid_stream = torch.randn((batch, seq_len, cfg.side_feat_dim), generator=gen)
    ask_stream = torch.randn((batch, seq_len, cfg.side_feat_dim), generator=gen)
    shared_stream = torch.randn((batch, seq_len, cfg.shared_feat_dim), generator=gen)
    bid_imp = torch.rand((batch, seq_len), generator=gen)
    ask_imp = torch.rand((batch, seq_len), generator=gen)
    u_bid, u_ask = build_hawkes_bank(bid_imp, ask_imp, num_modes=cfg.hawkes_modes)
    mid_ticks = torch.cumsum(torch.randn((batch, seq_len), generator=gen), dim=1)
    trade_signs = torch.where(
        torch.rand((batch, seq_len), generator=gen) > 0.5,
        torch.ones((batch, seq_len)),
        -torch.ones((batch, seq_len)),
    )
    trade_sizes = torch.rand((batch, seq_len), generator=gen) * 100.0
    _, disloc = compute_dislocation_and_anchor(
        mid_ticks, trade_signs, trade_sizes, permanent_eta=cfg.permanent_eta
    )
    target = EventTarget(
        dt_log=torch.randn((batch, seq_len), generator=gen),
        action=torch.randint(0, NUM_ACTIONS, (batch, seq_len), generator=gen),
        side=torch.randint(0, NUM_SIDES, (batch, seq_len), generator=gen),
        abs_tick=torch.randint(0, cfg.max_abs_tick, (batch, seq_len), generator=gen),
        size_bin=torch.randint(0, cfg.size_bins, (batch, seq_len), generator=gen),
        queue_bin=torch.randint(0, cfg.queue_bins, (batch, seq_len), generator=gen),
    )
    return cfg, bid_stream, ask_stream, shared_stream, disloc, u_bid, u_ask, target


def test_inv02_exact_bilateral_reflection_equivariance_fp32() -> None:
    """INV-02: |log P(R(e) | R(H)) - log P(e | H)| < 1e-5 in fp32 across all steps."""
    torch.manual_seed(1234)
    cfg, bid_s, ask_s, shared_s, disloc, u_bid, u_ask, target = _sample_inputs()
    model = QRHawkesSSM(cfg).eval()

    with torch.no_grad():
        out_orig = model(bid_s, ask_s, shared_s, disloc, u_bid, u_ask)
        lp_orig = model.event_log_prob(out_orig, target)

        out_refl = model(ask_s, bid_s, shared_s, -disloc, u_ask, u_bid)
        lp_refl = model.event_log_prob(out_refl, reflect_event_target(target))

    max_diff = float(torch.max(torch.abs(lp_refl - lp_orig)).item())
    assert max_diff < 1e-5, f"INV-02 violated: max |log P(R) - log P| = {max_diff}"

    # Verify h_sym invariance and h_anti antisymmetry directly.
    assert float(torch.max(torch.abs(out_refl["h_sym"] - out_orig["h_sym"])).item()) < 1e-5
    assert float(torch.max(torch.abs(out_refl["h_anti"] + out_orig["h_anti"])).item()) < 1e-5
    assert model.head_side.bias is None


def test_inv02_dislocation_restoring_force_signs() -> None:
    """Positive dislocation (P_mid > S_tilde) boosts ask replenishment and suppresses buy trades."""
    cfg = QRHawkesConfig()
    model = QRHawkesSSM(cfg).eval()
    zero_s = torch.zeros((1, 4, cfg.side_feat_dim))
    zero_sh = torch.zeros((1, 4, cfg.shared_feat_dim))
    zero_u = torch.zeros((1, 4, cfg.hawkes_modes))
    pos_d = torch.full((1, 4), 2.5)
    with torch.no_grad():
        out = model(zero_s, zero_s, zero_sh, pos_d, zero_u, zero_u)
    side_logits = out["side_logits_by_action"]  # (1, 4, 4, 2)
    # Action 0 (LimitAdd): ask (index 1) logit > bid (index 0) logit when D_t > 0.
    assert torch.all(side_logits[:, :, 0, 1] > side_logits[:, :, 0, 0])
    # Action 3 (MarketTrade): sell (index 1) logit > buy (index 0) logit when D_t > 0.
    assert torch.all(side_logits[:, :, 3, 1] > side_logits[:, :, 3, 0])


def test_inv03_validity_mask_sets_neg_inf_and_blocks_gumbel_selection() -> None:
    """INV-03: Masked outcomes become strictly -inf and are never picked by Gumbel-Max."""
    cfg, bid_s, ask_s, shared_s, disloc, u_bid, u_ask, _ = _sample_inputs(batch=2, seq_len=5)
    model = QRHawkesSSM(cfg).eval()

    action_valid = torch.ones((2, 5, NUM_ACTIONS), dtype=torch.bool)
    action_valid[..., 1] = False  # disallow cancel above resting depth
    side_valid = torch.tensor([True, False]).view(1, 1, 2).expand(2, 5, 2).clone()
    abs_tick_valid = torch.zeros((2, 5, cfg.max_abs_tick), dtype=torch.bool)
    abs_tick_valid[..., 3] = True
    size_valid = torch.ones((2, 5, cfg.size_bins), dtype=torch.bool)
    size_valid[..., 0] = False  # disallow non-positive size bin
    queue_valid = torch.ones((2, 5, cfg.queue_bins), dtype=torch.bool)
    queue_valid[..., 5:] = False

    mask = BookValidityMask(
        action_valid=action_valid,
        side_valid=side_valid,
        abs_tick_valid=abs_tick_valid,
        size_valid=size_valid,
        queue_valid=queue_valid,
    )
    with torch.no_grad():
        out = model(bid_s, ask_s, shared_s, disloc, u_bid, u_ask, validity_mask=mask)

    assert torch.all(torch.isneginf(out["action_logits"][..., 1]))
    assert torch.all(torch.isneginf(out["side_logits_by_action"][..., 1]))
    assert torch.all(torch.isneginf(out["size_logits"][..., 0]))
    assert torch.all(torch.isneginf(out["queue_logits"][..., 5:]))

    u = torch.rand((2, 5, cfg.max_abs_tick))
    picked = gumbel_max_sample(out["abs_tick_logits"], u)
    assert torch.all(picked == 3)

    # All-False mask must raise loudly instead of producing NaN.
    with pytest.raises(ValueError, match="zero valid choices"):
        apply_validity_mask(torch.zeros((2, 3)), torch.zeros((2, 3), dtype=torch.bool))


def test_selective_ssm_associative_scan_matches_sequential_and_batch_invariant() -> None:
    """Fixed binary-tree scan agrees with sequential recurrence and is batch-size invariant."""
    gen = torch.Generator().manual_seed(99)
    decay = torch.sigmoid(torch.randn((5, 31, 8), generator=gen))
    impulse = torch.randn((5, 31, 8), generator=gen)

    par = selective_ssm_associative_scan(decay, impulse)
    seq = sequential_ssm_scan(decay, impulse)
    assert torch.allclose(par, seq, atol=1e-5, rtol=1e-5)

    # Batch-size invariance: B=1 slice matches B=5 slice identically.
    single = selective_ssm_associative_scan(decay[2:3], impulse[2:3])
    assert torch.equal(par[2:3], single)
