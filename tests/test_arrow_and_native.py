"""Tests for Arrow schema, proofmark certificate verifier, and native PyO3 extension."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pytest
import torch

from chronicle_impact.arrow_schema import (
    SCHEMA_NAME,
    read_twin_path_ipc,
    table_to_ipc_bytes,
    validate_twin_path_table,
    write_twin_path_ipc,
)
from chronicle_impact.icaif26 import simulate_twin_path_table
from chronicle_impact.proofmark_compat import (
    CertificateVerificationError,
    rolling_lob_ofi_imbalance,
    sha256_bytes,
    verify_certificate_file,
)


def test_twin_path_v1_arrow_ipc_roundtrip(tmp_path: Path) -> None:
    tbl = simulate_twin_path_table(n_steps=20, seed=7)
    validate_twin_path_table(tbl)
    assert tbl.schema.metadata[b"schema_id"].decode("ascii") == SCHEMA_NAME
    out = tmp_path / "twin.arrow"
    write_twin_path_ipc(tbl, out)
    loaded = read_twin_path_ipc(out)
    assert loaded.num_rows == 60
    assert loaded.equals(tbl)

    # Corrupted arm_id must be rejected.
    bad_arms = pa.array([9] * tbl.num_rows, type=pa.uint8())
    bad = tbl.set_column(1, "arm_id", bad_arms)
    with pytest.raises(ValueError, match="invalid arm_id"):
        validate_twin_path_table(bad)


def test_proofmark_certificate_digest_and_tamper_detection(tmp_path: Path) -> None:
    kernel = tmp_path / "kernel.py"
    kernel.write_text("# dummy kernel\n", encoding="utf-8")
    digest = sha256_bytes(kernel.read_bytes())

    cert = tmp_path / "selective_ssm_associative_scan.proofmark.json"
    cert.write_text(
        json.dumps(
            {
                "kernel_id": "selective_ssm_associative_scan",
                "schema_version": "proofmark.cert.v1",
                "kernel_sha256": digest,
                "tree_topology": "hillis_steele_pow2",
                "certified": True,
            }
        ),
        encoding="utf-8",
    )
    parsed = verify_certificate_file(cert, kernel)
    assert parsed.kernel_id == "selective_ssm_associative_scan"
    assert parsed.certified is True

    kernel.write_text("# tampered kernel\n", encoding="utf-8")
    with pytest.raises(CertificateVerificationError, match="SHA-256 mismatch"):
        verify_certificate_file(cert, kernel)


def test_rolling_lob_ofi_imbalance_batch_invariant() -> None:
    gen = torch.Generator().manual_seed(55)
    bids = torch.rand((4, 12, 10), generator=gen) * 500.0
    asks = torch.rand((4, 12, 10), generator=gen) * 500.0
    full = rolling_lob_ofi_imbalance(bids, asks, levels=10)
    single = rolling_lob_ofi_imbalance(bids[2:3], asks[2:3], levels=10)
    assert full.shape == (4, 12, 2)
    assert torch.equal(full[2:3], single)


def test_native_pyo3_arrow_extension_roundtrip(tmp_path: Path) -> None:
    native = pytest.importorskip("chronicle_impact._native")
    batch = native.run_twin_rollout_arrow(n_steps=25, seed=20261222)
    # Zero-copy PyCapsule ingestion into PyArrow.
    tbl = pa.Table.from_batches([pa.record_batch(batch)])
    validate_twin_path_table(tbl)
    assert tbl.num_rows == 75
    ipc_bytes = table_to_ipc_bytes(tbl)
    assert native.validate_twin_path_ipc_bytes(ipc_bytes) == 75

    dbn_path = tmp_path / "fixture.dbn.zst"
    n = native.generate_synthetic_dbn_fixture(str(dbn_path), count=40, seed=7, symbol="MSFT")
    assert n == 40
    summary = json.loads(native.summarize_dbn_zst_json(str(dbn_path)))
    assert summary["event_count"] == 40
    assert summary["min_ts_in_delta_ns"] >= 12_000
