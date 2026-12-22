"""Latency-conditioned competing-risks adverse-selection survival curves.

Scores passive resting limit orders under three mutually exclusive competing risks:
- Cause 1 (``favorable_fill``): uninformed / mean-reverting fill
- Cause 2 (``toxic_sweep``): informed aggressive sweep followed by adverse markout
- Cause 3 (``cancel_expiry``): trader cancel or horizon expiry

Uses the exact Aalen-Johansen Cumulative Incidence Function (CIF) estimator so
that ``F_fav(t) + F_tox(t) + F_cxl(t) + S(t) == 1.0`` identically at every horizon.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from chronicle_impact.icaif26 import SplitMix64

CAUSE_CENSORED = 0
CAUSE_FAVORABLE = 1
CAUSE_TOXIC = 2
CAUSE_CANCEL = 3

CAUSE_NAMES = {
    CAUSE_FAVORABLE: "favorable_fill",
    CAUSE_TOXIC: "toxic_sweep",
    CAUSE_CANCEL: "cancel_expiry",
}


@dataclass(frozen=True)
class PassiveOrderOutcome:
    """Simulated or observed competing-risks passive resting order record."""

    time_ms: float
    cause: int  # 0=censored, 1=favorable, 2=toxic, 3=cancel
    latency_us: float
    queue_pos_norm: float
    imbalance: float


def aalen_johansen_cif(
    times: np.ndarray,
    causes: np.ndarray,
    time_grid: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exact Aalen-Johansen CIFs for causes {1, 2, 3} and overall survival S(t)."""
    t_arr = np.asarray(times, dtype=np.float64)
    c_arr = np.asarray(causes, dtype=np.int64)
    grid = np.asarray(time_grid, dtype=np.float64)
    if t_arr.shape != c_arr.shape or t_arr.ndim != 1:
        raise ValueError("times and causes must be 1-D arrays of equal length")

    n_total = len(t_arr)
    if n_total == 0:
        zeros = np.zeros_like(grid, dtype=np.float64)
        ones = np.ones_like(grid, dtype=np.float64)
        return {
            "time_grid_ms": grid,
            "survival": ones,
            "cif_favorable": zeros,
            "cif_toxic": zeros,
            "cif_cancel": zeros,
        }

    event_times = np.unique(t_arr[c_arr > 0])
    s_prev = 1.0
    cum = {CAUSE_FAVORABLE: 0.0, CAUSE_TOXIC: 0.0, CAUSE_CANCEL: 0.0}

    step_times: list[float] = [0.0]
    step_s: list[float] = [1.0]
    step_cifs: dict[int, list[float]] = {k: [0.0] for k in cum}

    for et in event_times:
        at_risk = int(np.sum(t_arr >= et))
        if at_risk <= 0:
            continue
        d_total = int(np.sum((t_arr == et) & (c_arr > 0)))
        for k in cum:
            d_k = int(np.sum((t_arr == et) & (c_arr == k)))
            cum[k] += s_prev * (d_k / at_risk)
            step_cifs[k].append(cum[k])
        s_prev *= 1.0 - (d_total / at_risk)
        step_times.append(float(et))
        step_s.append(s_prev)

    st_arr = np.asarray(step_times, dtype=np.float64)
    idx = np.clip(np.searchsorted(st_arr, grid, side="right") - 1, 0, len(st_arr) - 1)
    return {
        "time_grid_ms": grid,
        "survival": np.asarray(step_s, dtype=np.float64)[idx],
        "cif_favorable": np.asarray(step_cifs[CAUSE_FAVORABLE], dtype=np.float64)[idx],
        "cif_toxic": np.asarray(step_cifs[CAUSE_TOXIC], dtype=np.float64)[idx],
        "cif_cancel": np.asarray(step_cifs[CAUSE_CANCEL], dtype=np.float64)[idx],
    }


def simulate_latency_competing_risks(
    delta_lat_ns: int,
    *,
    n_orders: int = 1200,
    horizon_ms: float = 200.0,
    seed: int = 20261222,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate passive limit-order competing-risks times under wire latency ``delta_lat_ns``.

    As wire-to-matching-engine latency increases (``ts_in_delta``), toxic informed sweeps
    pick off stale resting quotes at a higher hazard rate while defensive cancels arrive
    too late to escape.
    """
    if delta_lat_ns < 0:
        raise ValueError("delta_lat_ns must be non-negative")
    lat_us = delta_lat_ns / 1_000.0
    rng = SplitMix64(seed ^ (delta_lat_ns & 0xFFFF_FFFF))

    # Latency shifts toxic hazard upward and slows defensive cancel hazard.
    lat_norm = math.log1p(lat_us / 50.0)
    lam_fav_base = 0.0110
    lam_tox_base = 0.0045 * (1.0 + 0.65 * lat_norm)
    lam_cxl_base = 0.0085 * math.exp(-0.22 * lat_norm)

    times = np.empty(n_orders, dtype=np.float64)
    causes = np.empty(n_orders, dtype=np.int64)
    for i in range(n_orders):
        # Mild queue-depth heterogeneity across orders.
        q_mult = math.exp(0.25 * rng.next_normal())
        lam_fav = lam_fav_base * q_mult
        lam_tox = lam_tox_base * (1.0 + 0.15 * max(q_mult - 1.0, 0.0))
        lam_cxl = lam_cxl_base

        t_fav = -math.log(rng.next_uniform01()) / lam_fav
        t_tox = -math.log(rng.next_uniform01()) / lam_tox
        t_cxl = -math.log(rng.next_uniform01()) / lam_cxl

        t_min = min(t_fav, t_tox, t_cxl)
        if t_min > horizon_ms:
            times[i] = horizon_ms
            causes[i] = CAUSE_CENSORED
        elif t_min == t_fav:
            times[i] = t_fav
            causes[i] = CAUSE_FAVORABLE
        elif t_min == t_tox:
            times[i] = t_tox
            causes[i] = CAUSE_TOXIC
        else:
            times[i] = t_cxl
            causes[i] = CAUSE_CANCEL
    return times, causes


def compute_toxicity_survival_report(
    latencies_ns: tuple[int, ...] = (5_000, 50_000, 250_000, 1_000_000),
    *,
    n_orders: int = 1200,
    horizon_ms: float = 200.0,
    grid_points: int = 41,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Compute latency-conditioned Aalen-Johansen survival curves across ``delta_lat_ns``."""
    time_grid = np.linspace(0.0, horizon_ms, grid_points)
    curves: list[dict[str, Any]] = []
    for lat_ns in latencies_ns:
        times, causes = simulate_latency_competing_risks(
            lat_ns,
            n_orders=n_orders,
            horizon_ms=horizon_ms,
            seed=seed,
        )
        aj = aalen_johansen_cif(times, causes, time_grid)
        tox_end = float(aj["cif_toxic"][-1])
        fav_end = float(aj["cif_favorable"][-1])
        cxl_end = float(aj["cif_cancel"][-1])
        surv_end = float(aj["survival"][-1])
        fill_total = fav_end + tox_end
        tox_share = tox_end / fill_total if fill_total > 1e-12 else 0.0
        curves.append(
            {
                "delta_lat_ns": int(lat_ns),
                "delta_lat_us": float(lat_ns / 1_000.0),
                "survival": [float(x) for x in aj["survival"]],
                "cif_favorable": [float(x) for x in aj["cif_favorable"]],
                "cif_toxic": [float(x) for x in aj["cif_toxic"]],
                "cif_cancel": [float(x) for x in aj["cif_cancel"]],
                "summary": {
                    "favorable_prob": fav_end,
                    "toxic_prob": tox_end,
                    "cancel_prob": cxl_end,
                    "censored_prob": surv_end,
                    "toxic_share_of_fills": float(tox_share),
                },
            }
        )
    return {
        "horizon_ms": float(horizon_ms),
        "n_orders_per_bucket": int(n_orders),
        "time_grid_ms": [float(x) for x in time_grid],
        "curves": curves,
    }
