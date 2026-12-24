"""Deterministic training and checkpoint utilities for ``QRHawkesSSM``."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from chronicle_impact import __version__
from chronicle_impact.models.qr_hawkes_ssm import (
    NUM_ACTIONS,
    NUM_SIDES,
    BookValidityMask,
    EventTarget,
    QRHawkesConfig,
    QRHawkesSSM,
    build_hawkes_bank,
    compute_dislocation_and_anchor,
    reflect_event_target,
)

CHECKPOINT_SCHEMA = "chronicle.qr_hawkes_ssm.ckpt.v1"


@dataclass(frozen=True)
class TrainingSummary:
    """Summary metrics recorded from a ``QRHawkesSSM`` calibration run."""

    steps: int
    batch_size: int
    seq_len: int
    initial_nll: float
    final_nll: float
    nll_reduction: float
    post_train_equivariance_err: float
    loss_history: list[float]
    checkpoint_path: str | None = None


def generate_synthetic_training_batch(
    batch_size: int,
    seq_len: int,
    config: QRHawkesConfig,
    *,
    seed: int = 20261222,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Build a deterministic synthetic L3 LOB batch exercising ``INV-02`` & ``INV-03``."""
    gen = torch.Generator().manual_seed(seed)

    bid_stream = torch.randn((batch_size, seq_len, config.side_feat_dim), generator=gen)
    ask_stream = torch.randn((batch_size, seq_len, config.side_feat_dim), generator=gen)
    shared_stream = torch.randn((batch_size, seq_len, config.shared_feat_dim), generator=gen)

    bid_impulse = torch.rand((batch_size, seq_len), generator=gen) * 0.8
    ask_impulse = torch.rand((batch_size, seq_len), generator=gen) * 0.8
    u_bid, u_ask = build_hawkes_bank(bid_impulse, ask_impulse, num_modes=config.hawkes_modes)

    trade_signs = torch.where(
        torch.rand((batch_size, seq_len), generator=gen) > 0.5,
        torch.ones((batch_size, seq_len)),
        -torch.ones((batch_size, seq_len)),
    )
    trade_sizes = torch.rand((batch_size, seq_len), generator=gen) * 20.0
    mid_steps = 0.25 * trade_signs + 0.1 * torch.randn((batch_size, seq_len), generator=gen)
    mid_ticks = torch.cumsum(mid_steps, dim=1)
    _, dislocation = compute_dislocation_and_anchor(
        mid_ticks,
        trade_signs,
        trade_sizes,
        permanent_eta=config.permanent_eta,
    )

    # Structured signal correlated with book imbalance and dislocation so AdamW lowers NLL.
    imbalance = (bid_stream[..., 0] - ask_stream[..., 0]) - 0.8 * dislocation
    side = torch.where(imbalance >= 0.0, 0, 1).long()
    spread_sig = shared_stream[..., 0]
    action = torch.clamp(torch.floor((spread_sig + 2.0) * 1.0).long(), 0, NUM_ACTIONS - 1)
    abs_tick = torch.clamp(
        torch.floor(torch.abs(imbalance) * 2.0).long(), 0, config.max_abs_tick - 1
    )
    size_bin = torch.clamp(torch.floor((spread_sig + 2.0) * 2.5).long(), 0, config.size_bins - 1)
    queue_bin = torch.clamp(
        torch.floor(torch.abs(shared_stream[..., 1]) * 3.0).long(), 0, config.queue_bins - 1
    )
    dt_noise = 0.05 * torch.randn((batch_size, seq_len), generator=gen)
    dt_log = -0.3 + 0.4 * shared_stream[..., 0] + dt_noise

    # Live book validity masks with realistic forbidden tails (targets guaranteed valid).
    action_valid = torch.ones((batch_size, seq_len, NUM_ACTIONS), dtype=torch.bool)
    side_valid = torch.ones((batch_size, seq_len, NUM_SIDES), dtype=torch.bool)
    abs_tick_valid = torch.ones((batch_size, seq_len, config.max_abs_tick), dtype=torch.bool)
    if config.max_abs_tick > 2:
        abs_tick_valid[..., -1] = False
        abs_tick_valid.scatter_(-1, abs_tick.unsqueeze(-1), True)
    size_valid = torch.ones((batch_size, seq_len, config.size_bins), dtype=torch.bool)
    queue_valid = torch.ones((batch_size, seq_len, config.queue_bins), dtype=torch.bool)

    dev = torch.device(device)
    target = EventTarget(
        dt_log=dt_log.to(dev),
        action=action.to(dev),
        side=side.to(dev),
        abs_tick=abs_tick.to(dev),
        size_bin=size_bin.to(dev),
        queue_bin=queue_bin.to(dev),
    )
    mask = BookValidityMask(
        action_valid=action_valid.to(dev),
        side_valid=side_valid.to(dev),
        abs_tick_valid=abs_tick_valid.to(dev),
        size_valid=size_valid.to(dev),
        queue_valid=queue_valid.to(dev),
    )
    return {
        "bid_stream": bid_stream.to(dev),
        "ask_stream": ask_stream.to(dev),
        "shared_stream": shared_stream.to(dev),
        "dislocation": dislocation.to(dev),
        "u_bid": u_bid.to(dev),
        "u_ask": u_ask.to(dev),
        "validity_mask": mask,
        "target": target,
    }


def measure_reflection_equivariance_error(model: QRHawkesSSM, batch: dict[str, Any]) -> float:
    """Return max ``|log P(R(e) | R(H)) - log P(e | H)|`` across ``batch`` in fp32."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = model(
                batch["bid_stream"],
                batch["ask_stream"],
                batch["shared_stream"],
                batch["dislocation"],
                batch["u_bid"],
                batch["u_ask"],
                validity_mask=batch["validity_mask"],
            )
            log_p = model.event_log_prob(out, batch["target"])

            mask: BookValidityMask = batch["validity_mask"]
            r_mask = BookValidityMask(
                action_valid=mask.action_valid,
                side_valid=torch.flip(mask.side_valid, dims=[-1]),
                abs_tick_valid=mask.abs_tick_valid,
                size_valid=mask.size_valid,
                queue_valid=mask.queue_valid,
            )
            r_out = model(
                batch["ask_stream"],
                batch["bid_stream"],
                batch["shared_stream"],
                -batch["dislocation"],
                batch["u_ask"],
                batch["u_bid"],
                validity_mask=r_mask,
            )
            r_log_p = model.event_log_prob(r_out, reflect_event_target(batch["target"]))
            return float(torch.max(torch.abs(r_log_p - log_p)).item())
    finally:
        if was_training:
            model.train()


def train_qr_hawkes_ssm(
    config: QRHawkesConfig | None = None,
    *,
    steps: int = 25,
    batch_size: int = 8,
    seq_len: int = 32,
    lr: float = 3e-3,
    seed: int = 20261222,
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
) -> tuple[QRHawkesSSM, TrainingSummary]:
    """Train ``QRHawkesSSM`` with AdamW on deterministic synthetic L3 sequences."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    torch.manual_seed(seed)
    cfg = config or QRHawkesConfig()
    model = QRHawkesSSM(cfg).to(device)
    batch = generate_synthetic_training_batch(
        batch_size, seq_len, cfg, seed=seed, device=device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    loss_history: list[float] = []
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(
            batch["bid_stream"],
            batch["ask_stream"],
            batch["shared_stream"],
            batch["dislocation"],
            batch["u_bid"],
            batch["u_ask"],
            validity_mask=batch["validity_mask"],
        )
        loss = -model.event_log_prob(outputs, batch["target"]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_history.append(float(loss.item()))

    model.eval()
    equiv_err = measure_reflection_equivariance_error(model, batch)
    ckpt_str: str | None = str(checkpoint_path) if checkpoint_path is not None else None
    summary = TrainingSummary(
        steps=steps,
        batch_size=batch_size,
        seq_len=seq_len,
        initial_nll=loss_history[0],
        final_nll=loss_history[-1],
        nll_reduction=loss_history[0] - loss_history[-1],
        post_train_equivariance_err=equiv_err,
        loss_history=loss_history,
        checkpoint_path=ckpt_str,
    )

    if checkpoint_path is not None:
        cpath = Path(checkpoint_path)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema": CHECKPOINT_SCHEMA,
                "package_version": __version__,
                "config": asdict(model.config),
                "state_dict": model.state_dict(),
                "summary": asdict(summary),
            },
            cpath,
        )

    return model, summary


def load_qr_hawkes_checkpoint(
    path: str | Path,
    *,
    device: str = "cpu",
) -> tuple[QRHawkesSSM, dict[str, Any]]:
    """Restore a saved ``QRHawkesSSM`` checkpoint and its training summary."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    if ckpt.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"unexpected checkpoint schema: {ckpt.get('schema')!r}")
    cfg = QRHawkesConfig(**ckpt["config"])
    model = QRHawkesSSM(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, dict(ckpt["summary"])
