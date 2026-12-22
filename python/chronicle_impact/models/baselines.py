"""Misspecified baseline impact simulator physics for the Policy Regret Matrix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimulatorPhysics:
    """Reduced-form transient/permanent impact law characterizing a LOB simulator.

    Impact curve under constant participation rate ``f = Q / (T * ADV)``:
        ``I(Q, t) = sigma_d * (Y_perm * f^delta + Y_trans * f^delta * g(t - T))``
    where ``g(tau) = (1 + tau / tau_0)^(-beta)`` after execution stops at ``t = T``.
    """

    name: str
    delta: float
    y_coeff: float
    perm_fraction: float  # Fraction remaining at t -> infinity
    decay_ratio_2t: float  # Expected I(2*T) / I(T)
    tau_0_frac: float  # Relaxation timescale relative to T
    gamma_temp: float  # Linear temporary execution slippage coeff (bps per unit rate)


STATIC_REPLAY = SimulatorPhysics(
    name="static_replay",
    delta=0.0,
    y_coeff=0.0,
    perm_fraction=0.0,
    decay_ratio_2t=0.0,
    tau_0_frac=0.0,
    gamma_temp=0.0,
)

SHORT_CONTEXT_SSM = SimulatorPhysics(
    name="short_context_ssm",
    delta=0.86,  # ICAIF '26 failure mode: delta > 0.75 overshoot
    y_coeff=0.95,
    perm_fraction=0.90,  # Almost no post-trade relaxation (fails C5)
    decay_ratio_2t=0.94,
    tau_0_frac=12.0,
    gamma_temp=0.45,
)

QR_HAWKES_SSM = SimulatorPhysics(
    name="qr_hawkes_ssm",
    delta=0.50,  # Square-root law (C4)
    y_coeff=0.68,  # Y in [0.30, 1.15]
    perm_fraction=0.35,  # ~2/3 retained at 2*T, relaxing smoothly toward permanent floor (C5)
    decay_ratio_2t=0.64,
    tau_0_frac=0.95,
    gamma_temp=0.22,
)


def propagator_kernel(tau: np.ndarray, physics: SimulatorPhysics) -> np.ndarray:
    """Evaluate transient relaxation kernel ``G(tau)`` for lag ``tau >= 0``."""
    out = np.zeros_like(tau, dtype=np.float64)
    pos = tau >= 0.0
    if physics.delta == 0.0 or physics.y_coeff == 0.0:
        return out
    if physics.perm_fraction >= 0.999 or physics.tau_0_frac <= 0.0:
        out[pos] = 1.0
        return out
    # Choose power-law exponent so that at tau = 1 (i.e. t = 2*T), G(1) ~= decay_ratio_2t.
    target = np.clip(physics.decay_ratio_2t, physics.perm_fraction + 1e-3, 0.999)
    ratio = (target - physics.perm_fraction) / (1.0 - physics.perm_fraction)
    denom = np.log1p(1.0 / physics.tau_0_frac)
    beta = float(-np.log(ratio) / max(denom, 1e-6))
    trans = (1.0 - physics.perm_fraction) * np.power(
        1.0 + np.maximum(tau[pos], 0.0) / physics.tau_0_frac, -beta
    )
    out[pos] = physics.perm_fraction + trans
    return out
