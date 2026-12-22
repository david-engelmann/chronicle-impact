"""Bilateral sign-reflection equivariant QR-Hawkes-SSM world model.

Enforces:
- INV-02: Exact bilateral sign-reflection equivariance
  ``|log P(R(e) | R(H)) - log P(e | H)| < 1e-5`` in fp32 (near-zero structurally).
- INV-03: Live book-validity logit masking to ``-inf`` prior to Gumbel-Max sampling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from chronicle_impact.models.ssm_scan import selective_ssm_associative_scan

ACTION_LIMIT_ADD = 0
ACTION_CANCEL = 1
ACTION_MODIFY = 2
ACTION_MARKET_TRADE = 3
NUM_ACTIONS = 4

SIDE_BID = 0  # +1
SIDE_ASK = 1  # -1
NUM_SIDES = 2


@dataclass(frozen=True)
class QRHawkesConfig:
    """Hyperparameters for ``QRHawkesSSM``."""

    side_feat_dim: int = 12
    shared_feat_dim: int = 5
    hawkes_modes: int = 12
    hidden_dim: int = 64
    max_abs_tick: int = 16
    queue_bins: int = 8
    size_bins: int = 12
    alpha_rep: float = 0.55
    alpha_adv: float = 0.45
    alpha_cxl: float = 0.25
    permanent_eta: float = 0.18
    propagator_scale: float = 0.08


@dataclass(frozen=True)
class BookValidityMask:
    """Live order-book validity bitmasks applied strictly before sampling (INV-03).

    All boolean tensors carry ``True`` for valid outcomes and ``False`` for outcomes
    that are physically impossible given the live matching engine state.
    """

    action_valid: torch.Tensor  # (..., NUM_ACTIONS)
    side_valid: torch.Tensor  # (..., NUM_SIDES)
    abs_tick_valid: torch.Tensor  # (..., max_abs_tick)
    size_valid: torch.Tensor  # (..., size_bins)
    queue_valid: torch.Tensor  # (..., queue_bins)


@dataclass(frozen=True)
class EventTarget:
    """Discrete + continuous event target used for log-likelihood and INV-02 checks."""

    dt_log: torch.Tensor  # (B, T)
    action: torch.Tensor  # (B, T) long in [0, NUM_ACTIONS)
    side: torch.Tensor  # (B, T) long in {0=Bid, 1=Ask}
    abs_tick: torch.Tensor  # (B, T) long in [0, max_abs_tick)
    size_bin: torch.Tensor  # (B, T) long in [0, size_bins)
    queue_bin: torch.Tensor  # (B, T) long in [0, queue_bins)


def apply_validity_mask(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mask invalid logits strictly to ``-inf`` prior to softmax or Gumbel-Max."""
    if logits.shape != valid.shape:
        raise ValueError(f"mask shape mismatch: logits {logits.shape} vs valid {valid.shape}")
    neg_inf = torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device)
    masked = torch.where(valid.bool(), logits, neg_inf)
    # Guard only against caller supplying an all-False mask (fail loudly instead of NaN).
    if torch.any(~valid.bool().any(dim=-1)):
        raise ValueError("validity mask has at least one row with zero valid choices")
    return masked


def reflect_event_target(target: EventTarget) -> EventTarget:
    """Apply bilateral reflection operator ``R`` to an event target (swaps Bid <-> Ask)."""
    return EventTarget(
        dt_log=target.dt_log,
        action=target.action,
        side=1 - target.side,
        abs_tick=target.abs_tick,
        size_bin=target.size_bin,
        queue_bin=target.queue_bin,
    )


def build_hawkes_bank(
    bid_impulse: torch.Tensor,
    ask_impulse: torch.Tensor,
    *,
    num_modes: int = 12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the K-mode log-spaced exponential Hawkes propagator bank.

    For ``k = 0..K-1``, decay rate ``beta_k = 2^(-k)`` yields per-event retention
    ``exp(-beta_k)``, spanning fast 1-event relaxation through ~2048-event memory.
    Uses ``selective_ssm_associative_scan`` so computation is batch-size invariant.

    Args:
        bid_impulse: Tensor ``(B, T)`` of non-negative bid-side event impulses.
        ask_impulse: Tensor ``(B, T)`` of non-negative ask-side event impulses.
        num_modes: Number of exponential modes ``K`` (default 12).

    Returns:
        Tuple ``(u_bid, u_ask)``, each of shape ``(B, T, K)``.
    """
    if bid_impulse.shape != ask_impulse.shape or bid_impulse.ndim != 2:
        raise ValueError("bid_impulse and ask_impulse must have matching shape (B, T)")
    device = bid_impulse.device
    dtype = bid_impulse.dtype
    exponents = torch.arange(num_modes, dtype=dtype, device=device)
    betas = torch.pow(torch.tensor(2.0, dtype=dtype, device=device), -exponents)
    decays = torch.exp(-betas).view(1, 1, num_modes).expand(
        bid_impulse.shape[0], bid_impulse.shape[1], num_modes
    )
    u_bid = selective_ssm_associative_scan(decays, bid_impulse.unsqueeze(-1).expand_as(decays))
    u_ask = selective_ssm_associative_scan(decays, ask_impulse.unsqueeze(-1).expand_as(decays))
    return u_bid, u_ask


def compute_dislocation_and_anchor(
    mid_ticks: torch.Tensor,
    trade_signs: torch.Tensor,
    trade_sizes: torch.Tensor,
    *,
    tick_size: float = 1.0,
    permanent_eta: float = 0.18,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Track latent efficient-price anchor ``S_tilde_t`` and dislocation ``D_t``.

    Under reflection ``R``, ``mid_ticks -> -mid_ticks`` (around origin) and
    ``trade_signs -> -trade_signs``, so ``S_tilde_t -> -S_tilde_t`` and
    ``D_t = (P_mid_t - S_tilde_t) / tick_size -> -D_t`` identically.
    """
    if mid_ticks.shape != trade_signs.shape or mid_ticks.shape != trade_sizes.shape:
        raise ValueError("mid_ticks, trade_signs, trade_sizes must share shape (B, T)")
    signed_impact = permanent_eta * trade_signs * torch.sqrt(torch.clamp(trade_sizes, min=0.0))
    # Causal anchor update: S_tilde_t = S_tilde_0 + sum_{s < t} delta_S_s (antisymmetric).
    # S_tilde_0 = mid_ticks[:, 0] anchors initial dislocation to 0.
    cum = torch.cumsum(signed_impact, dim=1)
    prev_cum = torch.zeros_like(cum)
    if cum.shape[1] > 1:
        prev_cum[:, 1:] = cum[:, :-1]
    s_tilde = mid_ticks[:, :1] + prev_cum
    dislocation = (mid_ticks - s_tilde) / tick_size
    return s_tilde, dislocation


class QRHawkesSSM(nn.Module):
    """Bilateral Sign-Reflection Equivariant Queue-Reactive Hawkes State-Space Model.

    Processes ``(bid_stream, ask_stream, +D_t, u_bid, u_ask)`` and its exact mirror
    ``(ask_stream, bid_stream, -D_t, u_ask, u_bid)`` through shared bilateral weights
    and a zero-bias diagonal selective SSM backbone, producing ``(h_plus, h_minus)``.

    - ``h_sym = 0.5 * (h_plus + h_minus)`` is strictly invariant under ``R`` and drives
      ``dt``, ``action``, ``abs_tick``, ``size_bin``, and ``queue_bin`` heads.
    - ``h_anti = 0.5 * (h_plus - h_minus)`` is strictly antisymmetric under ``R`` and
      drives the zero-bias ``side`` logit, modulated by dislocation ``D_t``.
    """

    def __init__(self, config: QRHawkesConfig | None = None) -> None:
        super().__init__()
        self.config = config or QRHawkesConfig()
        cfg = self.config
        in_dim = 2 * cfg.side_feat_dim + cfg.shared_feat_dim + 2 * cfg.hawkes_modes + 1

        # Shared bilateral encoder (bias allowed on symmetric backbone because both
        # oriented streams share identical parameters and swap under R).
        self.in_proj = nn.Linear(in_dim, cfg.hidden_dim)
        self.gate_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.val_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.out_norm = nn.LayerNorm(cfg.hidden_dim)

        # Learnable log-timescales for the 1-event-per-step selective SSM.
        self.log_a = nn.Parameter(torch.linspace(-3.5, -0.5, cfg.hidden_dim))

        # Learnable non-negative Hawkes propagator weights for dislocation coupling.
        self.raw_hawkes_w = nn.Parameter(torch.zeros(cfg.hawkes_modes))
        self.raw_alpha_rep = nn.Parameter(torch.tensor(math.log(math.expm1(cfg.alpha_rep))))
        self.raw_alpha_adv = nn.Parameter(torch.tensor(math.log(math.expm1(cfg.alpha_adv))))
        self.raw_alpha_cxl = nn.Parameter(torch.tensor(math.log(math.expm1(cfg.alpha_cxl))))

        # Symmetric heads driven strictly by h_sym = 0.5 * (h_plus + h_minus).
        self.head_dt = nn.Linear(cfg.hidden_dim, 2)  # mean, log_std of log(dt)
        self.head_action = nn.Linear(cfg.hidden_dim, NUM_ACTIONS)
        self.head_abs_tick = nn.Linear(cfg.hidden_dim, cfg.max_abs_tick)
        self.head_size = nn.Linear(cfg.hidden_dim, cfg.size_bins)
        self.head_queue = nn.Linear(cfg.hidden_dim, cfg.queue_bins)

        # Antisymmetric side head: strictly zero bias (INV-02)!
        self.head_side = nn.Linear(cfg.hidden_dim, 1, bias=False)

    def _encode_oriented(self, oriented: torch.Tensor) -> torch.Tensor:
        """Apply shared encoder + 1-event-per-step fixed-tree SSM scan."""
        z = F.silu(self.in_proj(oriented))
        # Selective retention in (0, 1) strictly per step.
        base_decay = torch.sigmoid(self.log_a).view(1, 1, -1)
        gate = torch.sigmoid(self.gate_proj(z))
        decay = base_decay * (0.5 + 0.5 * gate)
        impulse = (1.0 - decay) * torch.tanh(self.val_proj(z))
        h = selective_ssm_associative_scan(decay, impulse)
        return self.out_norm(h)

    def forward(
        self,
        bid_stream: torch.Tensor,
        ask_stream: torch.Tensor,
        shared_stream: torch.Tensor,
        dislocation: torch.Tensor,
        u_bid: torch.Tensor,
        u_ask: torch.Tensor,
        *,
        validity_mask: BookValidityMask | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute event distributions for every step ``(B, T)``.

        Args:
            bid_stream: ``(B, T, side_feat_dim)`` bid-side L3 features.
            ask_stream: ``(B, T, side_feat_dim)`` ask-side L3 features.
            shared_stream: ``(B, T, shared_feat_dim)`` symmetric features (spread, dt, etc.).
            dislocation: ``(B, T)`` signed dislocation ``(P_mid - S_tilde) / tick_size``.
            u_bid: ``(B, T, K)`` bid-side Hawkes propagator bank.
            u_ask: ``(B, T, K)`` ask-side Hawkes propagator bank.
            validity_mask: Optional live-book validity bitmasks (INV-03).

        Returns:
            Dictionary of distribution parameters and logits. ``side_logits_by_action``
            has shape ``(B, T, NUM_ACTIONS, NUM_SIDES)`` carrying exact dislocation
            modulation (opposite-side replenishment up, same-side aggression down).
        """
        d_col = dislocation.unsqueeze(-1)
        plus_in = torch.cat([bid_stream, ask_stream, shared_stream, u_bid, u_ask, d_col], dim=-1)
        minus_in = torch.cat([ask_stream, bid_stream, shared_stream, u_ask, u_bid, -d_col], dim=-1)

        # Shared bilateral weights guarantee R swaps h_plus <-> h_minus bit-for-bit.
        h_plus = self._encode_oriented(plus_in)
        h_minus = self._encode_oriented(minus_in)

        h_sym = 0.5 * (h_plus + h_minus)
        h_anti = 0.5 * (h_plus - h_minus)

        # Symmetric heads.
        dt_params = self.head_dt(h_sym)
        dt_mean = dt_params[..., 0]
        dt_log_std = torch.clamp(dt_params[..., 1], min=-4.0, max=2.0)
        action_logits = self.head_action(h_sym)
        abs_tick_logits = self.head_abs_tick(h_sym)
        size_logits = self.head_size(h_sym)
        queue_logits = self.head_queue(h_sym)

        # Antisymmetric side logit with zero bias + propagator-coupled dislocation modulation.
        hawkes_w = F.softplus(self.raw_hawkes_w)
        prop_imbalance = torch.sum((u_bid - u_ask) * hawkes_w.view(1, 1, -1), dim=-1)
        eff_disloc = dislocation + self.config.propagator_scale * prop_imbalance
        base_side_score = self.head_side(h_anti).squeeze(-1)

        alpha_rep = F.softplus(self.raw_alpha_rep)
        alpha_adv = F.softplus(self.raw_alpha_adv)
        alpha_cxl = F.softplus(self.raw_alpha_cxl)

        # When D_t > 0 (mid above efficient anchor S_tilde_t):
        # - LimitAdd: ask replenishment (side=-1) increases -> bid score shifts by -alpha_rep * D_t
        # - Cancel: bid cancels increase relative to ask -> bid score shifts by +alpha_cxl * D_t
        # - Modify: symmetric neutral (0.0 modulation)
        # - MarketTrade: aggressive buy consumption (side=+1) decreases -> -alpha_adv * D_t
        side_scores = torch.stack(
            [
                base_side_score - alpha_rep * eff_disloc,
                base_side_score + alpha_cxl * eff_disloc,
                base_side_score,
                base_side_score - alpha_adv * eff_disloc,
            ],
            dim=-1,
        )  # (B, T, NUM_ACTIONS)
        side_logits_by_action = torch.stack([side_scores, -side_scores], dim=-1)

        if validity_mask is not None:
            action_logits = apply_validity_mask(action_logits, validity_mask.action_valid)
            abs_tick_logits = apply_validity_mask(abs_tick_logits, validity_mask.abs_tick_valid)
            size_logits = apply_validity_mask(size_logits, validity_mask.size_valid)
            queue_logits = apply_validity_mask(queue_logits, validity_mask.queue_valid)
            expanded_side_valid = validity_mask.side_valid.unsqueeze(-2).expand_as(
                side_logits_by_action
            )
            side_logits_by_action = apply_validity_mask(side_logits_by_action, expanded_side_valid)

        return {
            "dt_mean": dt_mean,
            "dt_log_std": dt_log_std,
            "action_logits": action_logits,
            "side_logits_by_action": side_logits_by_action,
            "abs_tick_logits": abs_tick_logits,
            "size_logits": size_logits,
            "queue_logits": queue_logits,
            "h_sym": h_sym,
            "h_anti": h_anti,
            "effective_dislocation": eff_disloc,
        }

    def event_log_prob(
        self,
        outputs: dict[str, torch.Tensor],
        target: EventTarget,
    ) -> torch.Tensor:
        """Compute exact per-step event log-probability ``log P(e_t | H_t)``."""
        dt_std = torch.exp(outputs["dt_log_std"])
        log_p_dt = (
            -0.5 * ((target.dt_log - outputs["dt_mean"]) / dt_std) ** 2
            - outputs["dt_log_std"]
            - 0.5 * math.log(2.0 * math.pi)
        )
        log_p_action = F.log_softmax(outputs["action_logits"], dim=-1).gather(
            -1, target.action.unsqueeze(-1)
        ).squeeze(-1)

        side_log_probs = F.log_softmax(outputs["side_logits_by_action"], dim=-1)
        act_idx = target.action.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, NUM_SIDES)
        cond_side = side_log_probs.gather(-2, act_idx).squeeze(-2)
        log_p_side = cond_side.gather(-1, target.side.unsqueeze(-1)).squeeze(-1)

        log_p_tick = F.log_softmax(outputs["abs_tick_logits"], dim=-1).gather(
            -1, target.abs_tick.unsqueeze(-1)
        ).squeeze(-1)
        log_p_size = F.log_softmax(outputs["size_logits"], dim=-1).gather(
            -1, target.size_bin.unsqueeze(-1)
        ).squeeze(-1)
        log_p_queue = F.log_softmax(outputs["queue_logits"], dim=-1).gather(
            -1, target.queue_bin.unsqueeze(-1)
        ).squeeze(-1)

        return log_p_dt + log_p_action + log_p_side + log_p_tick + log_p_size + log_p_queue


def gumbel_max_sample(logits: torch.Tensor, uniform_01: torch.Tensor) -> torch.Tensor:
    """Sample categorical index via Gumbel-Max using caller-supplied uniforms (INV-04).

    Masked ``-inf`` entries stay strictly ``-inf`` and are never selected.
    """
    eps = 1e-12
    u = torch.clamp(uniform_01, min=eps, max=1.0 - eps)
    gumbel = -torch.log(-torch.log(u))
    return torch.argmax(logits + gumbel, dim=-1)
