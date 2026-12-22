"""Tests for ICAIF '26 C1..C5 harness, INV-05, INV-06, Regret Matrix, and Toxicity."""

from __future__ import annotations

import numpy as np
import pytest

from chronicle_impact.icaif26 import (
    compute_trailing_normalizer,
    day_clustered_bootstrap_ci,
    evaluate_icaif26_ladder,
    generate_synthetic_day_history,
)
from chronicle_impact.models.baselines import QR_HAWKES_SSM, SHORT_CONTEXT_SSM, STATIC_REPLAY
from chronicle_impact.shortfall_arena import compute_regret_matrix
from chronicle_impact.toxicity_hazard import (
    aalen_johansen_cif,
    compute_toxicity_survival_report,
)


def test_inv05_python_trailing_normalizer_rejects_leakage_and_short_history() -> None:
    days = generate_synthetic_day_history(40, seed=101)
    n1 = compute_trailing_normalizer(days, 25, window=20)
    assert (n1.window_start, n1.window_end) == (5, 25)

    mutated = list(days)
    for idx in range(25, 40):
        d = mutated[idx]
        mutated[idx] = type(d)(
            day_idx=d.day_idx,
            adv=d.adv * 100.0,
            sigma_d=d.sigma_d * 100.0,
            v_med=d.v_med * 100.0,
            intraday_profile=d.intraday_profile,
        )
    n2 = compute_trailing_normalizer(mutated, 25, window=20)
    assert n1.adv == n2.adv
    assert n1.sigma_d == n2.sigma_d
    assert n1.v_med == n2.v_med
    assert np.array_equal(n1.intraday_profile, n2.intraday_profile)

    with pytest.raises(ValueError, match="insufficient causal history"):
        compute_trailing_normalizer(days, 19, window=20)


def test_inv06_bootstrap_requires_20_days() -> None:
    with pytest.raises(ValueError, match="D >= 20"):
        day_clustered_bootstrap_ci(np.ones(19))
    mean, lo, hi = day_clustered_bootstrap_ci(np.linspace(0.0, 1.0, 25), n_boot=500, seed=7)
    assert lo <= mean <= hi


def test_icaif26_qr_hawkes_passes_all_while_baselines_fail() -> None:
    qr = evaluate_icaif26_ladder(QR_HAWKES_SSM, eval_days=25, seed=20261222, n_boot=800)
    assert qr["criteria"]["C1"]["passed"], qr["criteria"]["C1"]
    assert qr["criteria"]["C2"]["passed"], qr["criteria"]["C2"]
    assert qr["criteria"]["C3"]["passed"], qr["criteria"]["C3"]
    assert qr["criteria"]["C4"]["passed"], qr["criteria"]["C4"]
    assert qr["criteria"]["C5"]["passed"], qr["criteria"]["C5"]
    assert qr["all_passed"]

    sc = evaluate_icaif26_ladder(SHORT_CONTEXT_SSM, eval_days=25, seed=20261222, n_boot=800)
    assert not sc["criteria"]["C4"]["passed"]
    assert not sc["criteria"]["C5"]["passed"]

    st = evaluate_icaif26_ladder(STATIC_REPLAY, eval_days=25, seed=20261222, n_boot=800)
    assert not st["criteria"]["C2"]["passed"]
    assert not st["criteria"]["C3"]["passed"]


def test_regret_matrix_properties() -> None:
    report = compute_regret_matrix(eval_days=25, n_boot=400, seed=20261222)
    assert report["eval_days"] >= 20
    # Best in-world policy has exactly 0.0 regret on its own world.
    for world, oracle in report["oracle_by_world"].items():
        match = [
            e
            for e in report["entries"]
            if e["train_sim"] == world and e["policy"] == oracle and e["eval_sim"] == world
        ]
        assert len(match) == 1
        assert abs(match[0]["regret_bps"]) < 1e-12

    # Training adaptive_qr inside misspecified static_replay creates positive regret on truth.
    mis = [
        e
        for e in report["entries"]
        if e["train_sim"] == "static_replay"
        and e["policy"] == "adaptive_qr"
        and e["eval_sim"] == "qr_hawkes_ssm"
    ][0]
    assert mis["regret_bps"] > 0.0


def test_toxicity_competing_risks_mass_conservation_and_latency_monotonicity() -> None:
    report = compute_toxicity_survival_report(
        latencies_ns=(5_000, 50_000, 250_000, 1_000_000),
        n_orders=1200,
        seed=20261222,
    )
    shares = []
    for curve in report["curves"]:
        for i in range(len(report["time_grid_ms"])):
            total = (
                curve["survival"][i]
                + curve["cif_favorable"][i]
                + curve["cif_toxic"][i]
                + curve["cif_cancel"][i]
            )
            assert abs(total - 1.0) < 1e-12
        shares.append(curve["summary"]["toxic_share_of_fills"])
    # Higher wire latency must increase adverse-selection toxic fill share.
    assert shares[-1] > shares[0]

    # Empty cohort returns survival == 1.0 cleanly.
    empty = aalen_johansen_cif(np.array([]), np.array([], dtype=np.int64), np.array([0.0, 10.0]))
    assert np.all(empty["survival"] == 1.0)
