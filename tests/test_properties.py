"""Hypothesis property-based invariant tests for INV-02, INV-03, INV-05, and survival mass."""

from __future__ import annotations

import numpy as np
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from chronicle_impact.icaif26 import (
    DailyMarketStats,
    compute_trailing_normalizer,
    generate_synthetic_day_history,
)
from chronicle_impact.models.qr_hawkes_ssm import (
    QRHawkesConfig,
    QRHawkesSSM,
    apply_validity_mask,
    gumbel_max_sample,
)
from chronicle_impact.toxicity_hazard import aalen_johansen_cif
from chronicle_impact.train import (
    generate_synthetic_training_batch,
    measure_reflection_equivariance_error,
)


@settings(max_examples=20, deadline=None)
@given(
    batch_size=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=2, max_value=10),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_prop_inv02_reflection_equivariance(batch_size: int, seq_len: int, seed: int) -> None:
    torch.manual_seed(seed)
    cfg = QRHawkesConfig(hidden_dim=16, side_feat_dim=6, shared_feat_dim=3, hawkes_modes=4)
    model = QRHawkesSSM(cfg)
    batch = generate_synthetic_training_batch(batch_size, seq_len, cfg, seed=seed)
    err = measure_reflection_equivariance_error(model, batch)
    assert err < 1e-5


@settings(max_examples=20, deadline=None)
@given(
    k=st.integers(min_value=2, max_value=16),
    seed=st.integers(min_value=1, max_value=10_000),
    valid_flags=st.lists(st.booleans(), min_size=2, max_size=16),
)
def test_prop_inv03_mask_never_selects_invalid(k: int, seed: int, valid_flags: list[bool]) -> None:
    flags = (valid_flags * ((k // len(valid_flags)) + 1))[:k]
    if not any(flags):
        flags[0] = True
    valid = torch.tensor(flags, dtype=torch.bool).unsqueeze(0)
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn((1, k), generator=gen) * 5.0
    masked = apply_validity_mask(logits, valid)
    assert torch.all(torch.isneginf(masked[~valid]))
    uniforms = torch.rand((1, k), generator=gen)
    picked = int(gumbel_max_sample(masked, uniforms).item())
    assert flags[picked] is True


@settings(max_examples=20, deadline=None)
@given(
    window=st.integers(min_value=5, max_value=20),
    target_offset=st.integers(min_value=0, max_value=5),
    scale=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_prop_inv05_future_mutation_zero_leakage(
    window: int, target_offset: int, scale: float
) -> None:
    total = window + target_offset + 5
    base_days = generate_synthetic_day_history(total, seed=1234)
    target_day = window + target_offset
    ref = compute_trailing_normalizer(base_days, target_day, window=window)

    mutated = [
        DailyMarketStats(
            day_idx=d.day_idx,
            adv=d.adv * scale if d.day_idx >= target_day else d.adv,
            sigma_d=d.sigma_d * scale if d.day_idx >= target_day else d.sigma_d,
            v_med=d.v_med * scale if d.day_idx >= target_day else d.v_med,
            intraday_profile=(
                tuple(x * scale for x in d.intraday_profile)
                if d.day_idx >= target_day
                else d.intraday_profile
            ),
        )
        for d in base_days
    ]
    after = compute_trailing_normalizer(mutated, target_day, window=window)
    assert after.adv == ref.adv
    assert after.sigma_d == ref.sigma_d
    assert after.v_med == ref.v_med
    assert np.array_equal(after.intraday_profile, ref.intraday_profile)


@settings(max_examples=20, deadline=None)
@given(
    events=st.lists(
        st.tuples(
            st.floats(min_value=0.1, max_value=200.0, allow_nan=False, allow_infinity=False),
            st.integers(min_value=0, max_value=3),
        ),
        min_size=1,
        max_size=80,
    )
)
def test_prop_aalen_johansen_mass_conservation(events: list[tuple[float, int]]) -> None:
    times = np.array([t for t, _ in events], dtype=np.float64)
    causes = np.array([c for _, c in events], dtype=np.int64)
    grid = np.linspace(0.0, 220.0, 25)
    aj = aalen_johansen_cif(times, causes, grid)
    total = aj["survival"] + aj["cif_favorable"] + aj["cif_toxic"] + aj["cif_cancel"]
    assert np.allclose(total, 1.0, atol=1e-9)
    for key in ("cif_favorable", "cif_toxic", "cif_cancel"):
        assert np.all(np.diff(aj[key]) >= -1e-12)
