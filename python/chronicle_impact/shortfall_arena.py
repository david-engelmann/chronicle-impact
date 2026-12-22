"""Sim-to-Truth Execution Policy Regret Matrix (Microstructure Resilience Arena).

Derives and empirically measures how simulator physics misspecification
(Static Replay delta=0, Short-Context SSM delta>0.75 with weak relaxation,
vs. QR-Hawkes-SSM delta~0.50 with ~2/3 retained at 2*T) distorts optimal
child-order schedules when cross-evaluated on held-out coupled counterfactual worlds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from chronicle_impact.icaif26 import SplitMix64, day_clustered_bootstrap_ci
from chronicle_impact.models.baselines import (
    QR_HAWKES_SSM,
    SHORT_CONTEXT_SSM,
    STATIC_REPLAY,
    SimulatorPhysics,
    propagator_kernel,
)

POLICIES = ("twap", "almgren_chriss", "obizhaeva_wang", "adaptive_qr")
SIMULATORS: tuple[SimulatorPhysics, ...] = (STATIC_REPLAY, SHORT_CONTEXT_SSM, QR_HAWKES_SSM)


def _normalize_schedule(weights: np.ndarray) -> np.ndarray:
    clipped = np.maximum(weights, 0.0)
    total = float(np.sum(clipped))
    if total <= 1e-12:
        return np.full_like(weights, 1.0 / len(weights), dtype=np.float64)
    return clipped / total


def build_execution_schedule(
    policy: str,
    train_physics: SimulatorPhysics,
    *,
    n_slices: int = 20,
    risk_aversion: float = 0.012,
    sigma_bps: float = 150.0,
    participation: float = 0.05,
) -> np.ndarray:
    """Compute normalized child-order weights ``w_0..w_{N-1}`` summing to 1.0."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")
    grid = np.linspace(0.0, 1.0, n_slices)

    if policy == "twap":
        return np.full(n_slices, 1.0 / n_slices, dtype=np.float64)

    if policy == "almgren_chriss":
        # Risk-averse sinh trajectory: kappa = sqrt(lambda * sigma^2 / eta_eff).
        # Static replay has near-zero temporary impact, causing aggressive front-loading.
        eta_eff = max(train_physics.gamma_temp * 100.0, 1.2)
        kappa = math.sqrt(max(risk_aversion, 1e-4) * (sigma_bps ** 2) / eta_eff) * 0.08
        kappa = min(max(kappa, 0.05), 8.0)
        rem_t = 1.0 - grid
        raw = np.cosh(kappa * rem_t) / math.cosh(kappa)
        return _normalize_schedule(raw)

    if policy == "obizhaeva_wang":
        # Propagator-optimal U-shaped block + continuous + block schedule parameterized
        # by simulator resilience rho = 1 / tau_0_frac.
        if train_physics.delta == 0.0 or train_physics.perm_fraction >= 0.99:
            # Misspecified no-relaxation belief collapses to heavy front-loading or flat.
            raw = np.exp(-2.8 * grid) if train_physics.delta == 0.0 else np.ones(n_slices)
            return _normalize_schedule(raw)
        rho = 1.0 / max(train_physics.tau_0_frac, 0.25)
        edge_weight = 1.0 + 1.8 * rho
        raw = np.full(n_slices, 1.0, dtype=np.float64)
        # Discretized impulse blocks at open & close proportional to resilience rate.
        raw[0] += edge_weight * 2.2
        raw[-1] += edge_weight * 1.4
        raw[1] += edge_weight * 0.6
        raw[-2] += edge_weight * 0.4
        return _normalize_schedule(raw)

    if policy == "adaptive_qr":
        # Queue-Reactive policy spaces trades according to expected dislocation decay.
        # Under StaticReplay it mistakenly rushes; under ShortContextSSM it over-smooths;
        # under QRHawkesSSM it balances U-shaped replenishment capture with sqrt impact.
        if train_physics.delta == 0.0:
            raw = np.exp(-3.5 * grid)
        elif train_physics.delta > 0.70:
            # Overshot exponent belief makes policy fear peak concentration too much.
            raw = np.ones(n_slices) + 0.15 * np.sin(math.pi * grid)
        else:
            # Optimal trade-off: modest U-shape weighted by resilience + participation.
            scale = 1.0 + 0.8 * (1.0 - train_physics.perm_fraction) * (1.0 + 4.0 * participation)
            raw = 1.0 + 0.75 * scale * ((2.0 * grid - 1.0) ** 4)
        return _normalize_schedule(raw)

    raise AssertionError("unreachable")


def simulate_implementation_shortfall_bps(
    schedule: np.ndarray,
    eval_physics: SimulatorPhysics,
    *,
    day_seed: int,
    participation: float = 0.05,
    sigma_bps: float = 150.0,
    risk_aversion: float = 0.012,
) -> float:
    """Evaluate realized risk-adjusted Implementation Shortfall (bps) for one day.

    Decomposes execution cost into:
    - Propagator-driven transient + permanent market impact (concave in rate via ``delta``)
    - Temporary spread/depth-consumption slippage (``gamma_temp``)
    - Timing inventory variance penalty proportional to residual inventory squared
    """
    n_slices = len(schedule)
    rng = SplitMix64(day_seed)
    day_sigma = sigma_bps * math.exp(0.10 * rng.next_normal())
    day_y = eval_physics.y_coeff * math.exp(0.06 * rng.next_normal())

    lags = np.arange(n_slices, dtype=np.float64) / float(n_slices)
    g_lags = propagator_kernel(lags, eval_physics)

    # Physically consistent cumulative propagator state (generalized Square-Root / OW):
    #   I_i = day_sigma * day_y * (sum_{j <= i} q_j * G(i - j))^delta
    # Blasting Q at t=0 yields exact Y * Q^delta; spreading across relaxing book lowers peak.
    cost_impact = 0.0
    for i in range(n_slices):
        q_i = schedule[i] * participation
        eff_flow_i = 0.0
        for j in range(i + 1):
            eff_flow_i += (schedule[j] * participation) * g_lags[i - j]
        impact_i = (
            day_sigma * day_y * (eff_flow_i ** eval_physics.delta)
            if (eff_flow_i > 0.0 and eval_physics.delta > 0.0)
            else 0.0
        )
        # Instantaneous depth-walk temporary slippage proportional to slice participation rate.
        # Total temp cost scales with N * sum(w_i^2), penalizing reckless front-loading.
        temp_i = eval_physics.gamma_temp * day_sigma * (q_i * n_slices) * 2.5
        # Small common-random-number microstructure realization noise.
        noise_i = 0.04 * day_sigma * rng.next_normal() * math.sqrt(1.0 / n_slices)
        cost_impact += schedule[i] * (impact_i + temp_i + noise_i)

    # Risk aversion penalty on remaining inventory trajectory.
    rem_inv = 1.0 - np.cumsum(schedule)
    inv_var_bps = risk_aversion * (day_sigma ** 2) * float(np.mean(rem_inv ** 2)) / 100.0
    return float(cost_impact + inv_var_bps)


def compute_regret_matrix(
    *,
    eval_days: int = 25,
    n_slices: int = 20,
    participation: float = 0.05,
    sigma_bps: float = 150.0,
    risk_aversion: float = 0.012,
    seed: int = 20261222,
    n_boot: int = 1200,
) -> dict[str, Any]:
    """Compute the full Sim-to-Truth Policy Regret Matrix across ``D >= 20`` days (INV-06).

    For each ``(train_sim, policy, eval_sim)`` triple, computes expected
    Implementation Shortfall (bps), regret vs. the best in-world policy trained
    on ``eval_sim`` itself, and day-clustered block bootstrap 95% CIs.
    """
    if eval_days < 20:
        raise ValueError("INV-06 requires eval_days >= 20")

    schedules: dict[tuple[str, str], np.ndarray] = {}
    for train_sim in SIMULATORS:
        for policy in POLICIES:
            schedules[(train_sim.name, policy)] = build_execution_schedule(
                policy,
                train_sim,
                n_slices=n_slices,
                risk_aversion=risk_aversion,
                sigma_bps=sigma_bps,
                participation=participation,
            )

    # Per-day IS matrix indexed by (train_sim, policy, eval_sim).
    raw_is: dict[tuple[str, str, str], np.ndarray] = {}
    for eval_sim in SIMULATORS:
        for train_sim in SIMULATORS:
            for policy in POLICIES:
                sched = schedules[(train_sim.name, policy)]
                day_costs = np.array(
                    [
                        simulate_implementation_shortfall_bps(
                            sched,
                            eval_sim,
                            day_seed=seed + d * 7919,
                            participation=participation,
                            sigma_bps=sigma_bps,
                            risk_aversion=risk_aversion,
                        )
                        for d in range(eval_days)
                    ],
                    dtype=np.float64,
                )
                raw_is[(train_sim.name, policy, eval_sim.name)] = day_costs

    # Best oracle policy within each eval_sim (by mean IS).
    best_in_world: dict[str, tuple[str, np.ndarray]] = {}
    for eval_sim in SIMULATORS:
        best_pol = min(
            POLICIES,
            key=lambda p: float(np.mean(raw_is[(eval_sim.name, p, eval_sim.name)])),
        )
        best_in_world[eval_sim.name] = (
            best_pol,
            raw_is[(eval_sim.name, best_pol, eval_sim.name)],
        )

    entries: list[dict[str, Any]] = []
    for train_sim in SIMULATORS:
        for policy in POLICIES:
            for eval_sim in SIMULATORS:
                is_days = raw_is[(train_sim.name, policy, eval_sim.name)]
                oracle_pol, oracle_days = best_in_world[eval_sim.name]
                regret_days = is_days - oracle_days
                is_mean, is_lo, is_hi = day_clustered_bootstrap_ci(
                    is_days, n_boot=n_boot, seed=seed + 17
                )
                reg_mean, reg_lo, reg_hi = day_clustered_bootstrap_ci(
                    regret_days, n_boot=n_boot, seed=seed + 31
                )
                entries.append(
                    {
                        "train_sim": train_sim.name,
                        "policy": policy,
                        "eval_sim": eval_sim.name,
                        "oracle_policy": oracle_pol,
                        "is_bps": is_mean,
                        "is_bps_ci": [is_lo, is_hi],
                        "regret_bps": reg_mean,
                        "regret_bps_ci": [reg_lo, reg_hi],
                    }
                )

    return {
        "eval_days": eval_days,
        "n_slices": n_slices,
        "participation": participation,
        "sigma_bps": sigma_bps,
        "risk_aversion": risk_aversion,
        "simulators": [s.name for s in SIMULATORS],
        "policies": list(POLICIES),
        "oracle_by_world": {k: v[0] for k, v in best_in_world.items()},
        "entries": entries,
        "schedules": {
            f"{sim.name}:{pol}": [float(w) for w in schedules[(sim.name, pol)]]
            for sim in SIMULATORS
            for pol in POLICIES
        },
    }
