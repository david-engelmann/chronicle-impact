"""Tests for end-to-end QRHawkesSSM training loop, checkpointing, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from chronicle_impact.cli import main as cli_main
from chronicle_impact.train import (
    generate_synthetic_training_batch,
    load_qr_hawkes_checkpoint,
    train_qr_hawkes_ssm,
)


def test_qr_hawkes_training_reduces_nll_and_preserves_inv02(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "qr_hawkes_ssm.pt"
    model, summary = train_qr_hawkes_ssm(
        steps=20,
        batch_size=6,
        seq_len=24,
        lr=4e-3,
        seed=20261222,
        checkpoint_path=ckpt_path,
    )
    assert summary.final_nll < summary.initial_nll - 0.15
    assert summary.nll_reduction > 0.15
    assert summary.post_train_equivariance_err < 1e-5
    assert model.head_side.bias is None
    assert ckpt_path.is_file()

    restored, restored_summary = load_qr_hawkes_checkpoint(ckpt_path)
    assert restored_summary["steps"] == 20
    assert abs(restored_summary["final_nll"] - summary.final_nll) < 1e-9

    batch = generate_synthetic_training_batch(2, 12, model.config, seed=99)
    with torch.no_grad():
        orig_out = model(
            batch["bid_stream"],
            batch["ask_stream"],
            batch["shared_stream"],
            batch["dislocation"],
            batch["u_bid"],
            batch["u_ask"],
            validity_mask=batch["validity_mask"],
        )
        rest_out = restored(
            batch["bid_stream"],
            batch["ask_stream"],
            batch["shared_stream"],
            batch["dislocation"],
            batch["u_bid"],
            batch["u_ask"],
            validity_mask=batch["validity_mask"],
        )
    assert torch.equal(orig_out["action_logits"], rest_out["action_logits"])
    assert torch.equal(orig_out["side_logits_by_action"], rest_out["side_logits_by_action"])


def test_cli_train_smoke(tmp_path: Path) -> None:
    out_json = tmp_path / "train_summary.json"
    ckpt_path = tmp_path / "model.pt"
    rc = cli_main(
        [
            "train",
            "--steps",
            "6",
            "--batch-size",
            "4",
            "--seq-len",
            "16",
            "--lr",
            "4e-3",
            "--checkpoint",
            str(ckpt_path),
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["steps"] == 6
    assert payload["final_nll"] < payload["initial_nll"]
    assert payload["post_train_equivariance_err"] < 1e-5
    assert ckpt_path.is_file()
