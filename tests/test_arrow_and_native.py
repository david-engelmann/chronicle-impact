"""Tests for Arrow schema, proofmark certificate verifier, and native PyO3 extension."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pytest
import torch

from chronicle_impact.arrow_schema import (
    SCHEMA_NAME,
    TWIN_PATH_SCHEMA,
    read_twin_path_ipc,
    table_to_ipc_bytes,
    validate_twin_path_table,
    write_twin_path_ipc,
)
from chronicle_impact.icaif26 import simulate_twin_path_table
from chronicle_impact.proofmark_compat import (
    CertificateVerificationError,
    canonicalize_json,
    discover_local_proofmark_certs,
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


def _make_nested_cert_v1() -> dict:
    witness = {"b": 37, "m": 129, "n": 257, "k": 513, "tp_degree": 2, "block_dim_x": 128}
    payload = {
        "schema": "proofmark.cert.v1",
        "kernel_id": "selective_ssm_associative_scan",
        "source_hash": "a" * 64,
        "ptx_sha256": "a" * 64,
        "sm_target": "sm_90a",
        "lean_theorem_digest": "b" * 64,
        "precondition_witness": witness,
        "precondition_witness_hash": sha256_bytes(canonicalize_json(witness).encode("utf-8")),
        "tree_signature": "blelloch_bin_scan_d7",
        "tree_depth": 7,
        "fp_format": "fp32",
        "error_bound_formula": "(1 + 2^-24)^7",
        "obligations_passed": ["PO-01", "PO-02", "PO-03", "PO-04", "PO-05", "PO-06"],
        "axioms_used": ["propext", "Classical.choice", "Quot.sound"],
    }
    return {
        "payload": payload,
        "payload_jcs_sha256": sha256_bytes(canonicalize_json(payload).encode("utf-8")),
        "public_key_hex": "00" * 32,
        "signature_hex": "00" * 64,
    }


def test_proofmark_cert_v1_envelope_and_fail_closed_checks(tmp_path: Path) -> None:
    cert_path = tmp_path / "cert.proofmark.json"
    cert = _make_nested_cert_v1()
    cert_path.write_text(json.dumps(cert), encoding="utf-8")
    parsed = verify_certificate_file(cert_path)
    assert parsed.kernel_id == "selective_ssm_associative_scan"
    assert parsed.tree_depth == 7
    assert parsed.sm_target == "sm_90a"
    assert "PO-06" in parsed.obligations_passed

    # 1. Tampered payload_jcs_sha256 must fail closed.
    bad_digest = _make_nested_cert_v1()
    bad_digest["payload_jcs_sha256"] = "f" * 64
    cert_path.write_text(json.dumps(bad_digest), encoding="utf-8")
    with pytest.raises(CertificateVerificationError, match="digest mismatch"):
        verify_certificate_file(cert_path)

    # 2. Forbidden axiom (sorryAx) must fail closed.
    bad_axiom = _make_nested_cert_v1()
    bad_axiom["payload"]["axioms_used"].append("sorryAx")
    bad_axiom["payload_jcs_sha256"] = sha256_bytes(
        canonicalize_json(bad_axiom["payload"]).encode("utf-8")
    )
    cert_path.write_text(json.dumps(bad_axiom), encoding="utf-8")
    with pytest.raises(CertificateVerificationError, match="forbidden axiom"):
        verify_certificate_file(cert_path)

    # 3. Missing PO-06 obligation must fail closed.
    bad_po = _make_nested_cert_v1()
    bad_po["payload"]["obligations_passed"].remove("PO-06")
    bad_po["payload_jcs_sha256"] = sha256_bytes(
        canonicalize_json(bad_po["payload"]).encode("utf-8")
    )
    cert_path.write_text(json.dumps(bad_po), encoding="utf-8")
    with pytest.raises(CertificateVerificationError, match="missing required obligation"):
        verify_certificate_file(cert_path)

    # 4. Divisible vacuous precondition witness (b=32) must fail closed.
    bad_w = _make_nested_cert_v1()
    bad_w["payload"]["precondition_witness"]["b"] = 32
    bad_w["payload"]["precondition_witness_hash"] = sha256_bytes(
        canonicalize_json(bad_w["payload"]["precondition_witness"]).encode("utf-8")
    )
    bad_w["payload_jcs_sha256"] = sha256_bytes(
        canonicalize_json(bad_w["payload"]).encode("utf-8")
    )
    cert_path.write_text(json.dumps(bad_w), encoding="utf-8")
    with pytest.raises(CertificateVerificationError, match="non-vacuity"):
        verify_certificate_file(cert_path)


def test_sibling_proofmark_certs_verified_if_present() -> None:
    found = discover_local_proofmark_certs()
    if not found:
        pytest.skip("sibling proofmark repo not present")
    has_sig_verifier = False
    try:
        import proofmark_gpu._proofmark  # type: ignore[import-not-found]  # noqa: F401

        has_sig_verifier = True
    except ImportError:
        try:
            import cryptography.hazmat.primitives.asymmetric.ed25519  # noqa: F401

            has_sig_verifier = True
        except ImportError:
            pass

    for kernel_id, cert_path in found.items():
        parsed = verify_certificate_file(cert_path, paranoid=has_sig_verifier)
        assert parsed.kernel_id == kernel_id
        assert parsed.certified is True
        assert parsed.schema_version == "proofmark.cert.v1"


def test_simulate_twin_path_native_and_python_schema_parity() -> None:
    py_tbl = simulate_twin_path_table(n_steps=20, seed=20261222, use_native=False)
    validate_twin_path_table(py_tbl)
    assert py_tbl.num_rows == 60
    assert py_tbl.schema.equals(TWIN_PATH_SCHEMA)
    assert py_tbl.column("arm_id").to_pylist() == [0, 1, 2] * 20

    pytest.importorskip("chronicle_impact._native")
    rs_tbl = simulate_twin_path_table(n_steps=20, seed=20261222, use_native=True)
    validate_twin_path_table(rs_tbl)
    assert rs_tbl.num_rows == 60
    assert rs_tbl.schema.equals(TWIN_PATH_SCHEMA)
    assert rs_tbl.column("arm_id").to_pylist() == [0, 1, 2] * 20
