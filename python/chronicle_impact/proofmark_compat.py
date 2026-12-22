"""Cross-repo ``proofmark`` certificate verification and batch-invariant kernel hooks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

CERT_SCHEMA_VERSION = "proofmark.cert.v1"
EXPECTED_KERNELS = (
    "selective_ssm_associative_scan",
    "rolling_lob_ofi_imbalance",
)


@dataclass(frozen=True)
class KernelCertificate:
    """Parsed ``.proofmark.json`` certificate metadata."""

    kernel_id: str
    schema_version: str
    kernel_sha256: str
    tree_topology: str
    certified: bool
    signature_hex: str | None = None
    public_key_hex: str | None = None


class CertificateVerificationError(RuntimeError):
    """Raised when a ``proofmark`` certificate fails integrity checks."""


def sha256_bytes(payload: bytes) -> str:
    """Return lowercase hex SHA-256 digest of ``payload``."""
    return hashlib.sha256(payload).hexdigest()


def verify_certificate_file(
    cert_path: str | Path,
    kernel_source_path: str | Path | None = None,
    *,
    require_signature: bool = False,
) -> KernelCertificate:
    """Verify a ``.proofmark.json`` digest (and optional Ed25519 signature)."""
    cpath = Path(cert_path)
    if not cpath.is_file():
        raise CertificateVerificationError(f"certificate file not found: {cpath}")

    raw: dict[str, Any] = json.loads(cpath.read_text(encoding="utf-8"))
    kernel_id = str(raw.get("kernel_id", ""))
    expected_digest = str(raw.get("kernel_sha256", "")).lower()
    tree_topology = str(raw.get("tree_topology", ""))
    certified = bool(raw.get("certified", False))

    if not kernel_id or not expected_digest:
        raise CertificateVerificationError("certificate missing kernel_id or kernel_sha256")
    if not certified:
        raise CertificateVerificationError(f"kernel {kernel_id!r} is marked uncertified")

    if kernel_source_path is not None:
        kpath = Path(kernel_source_path)
        if not kpath.is_file():
            raise CertificateVerificationError(f"kernel source not found: {kpath}")
        actual_digest = sha256_bytes(kpath.read_bytes())
        if actual_digest != expected_digest:
            raise CertificateVerificationError(
                f"SHA-256 mismatch for {kernel_id!r}: "
                f"expected {expected_digest}, got {actual_digest}"
            )

    sig_hex = raw.get("signature_hex")
    pub_hex = raw.get("public_key_hex")
    if require_signature:
        if not sig_hex or not pub_hex:
            raise CertificateVerificationError(
                f"strict signature verification requested but {cpath} lacks Ed25519 fields"
            )
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        except ImportError as exc:
            raise CertificateVerificationError(
                "Ed25519 verification requires the optional 'cryptography' package"
            ) from exc
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(str(pub_hex)))
        signed_payload = f"{kernel_id}:{expected_digest}:{tree_topology}".encode("ascii")
        try:
            pub.verify(bytes.fromhex(str(sig_hex)), signed_payload)
        except Exception as exc:
            raise CertificateVerificationError(
                f"Ed25519 signature invalid for {kernel_id!r}"
            ) from exc

    return KernelCertificate(
        kernel_id=kernel_id,
        schema_version=str(raw.get("schema_version", CERT_SCHEMA_VERSION)),
        kernel_sha256=expected_digest,
        tree_topology=tree_topology,
        certified=certified,
        signature_hex=str(sig_hex) if sig_hex is not None else None,
        public_key_hex=str(pub_hex) if pub_hex is not None else None,
    )


def rolling_lob_ofi_imbalance(
    bid_depths: torch.Tensor,
    ask_depths: torch.Tensor,
    *,
    levels: int = 10,
) -> torch.Tensor:
    """Batch-invariant fixed binary-tree rolling L3 depth imbalance and OFI.

    Uses a deterministic power-of-two pairwise reduction over price levels so
    results do not vary with batch size ``B`` (matching ``proofmark`` contract).

    Args:
        bid_depths: Tensor of shape ``(B, T, L)`` with non-negative bid quantities.
        ask_depths: Tensor of shape ``(B, T, L)`` with non-negative ask quantities.
        levels: Number of levels to reduce (padded to next power of two).

    Returns:
        Tensor of shape ``(B, T, 2)`` containing ``[depth_imbalance, ofi_norm]``.
    """
    if bid_depths.shape != ask_depths.shape:
        raise ValueError(f"depth shape mismatch: {bid_depths.shape} vs {ask_depths.shape}")
    if bid_depths.ndim != 3:
        raise ValueError(f"expected rank-3 (B, T, L) tensors, got rank {bid_depths.ndim}")

    used = min(levels, bid_depths.shape[-1])
    bid = bid_depths[..., :used]
    ask = ask_depths[..., :used]

    # Pad to power of two for a fixed binary reduction tree across all batch sizes.
    width = 1
    while width < used:
        width <<= 1
    if width > used:
        pad = (0, width - used)
        bid = torch.nn.functional.pad(bid, pad)
        ask = torch.nn.functional.pad(ask, pad)

    bid_sum = _fixed_tree_sum(bid)
    ask_sum = _fixed_tree_sum(ask)
    total = bid_sum + ask_sum
    denom = torch.where(total > 0, total, torch.ones_like(total))
    imbalance = (bid_sum - ask_sum) / denom

    # Event-by-event OFI proxy: delta(bid_sum) - delta(ask_sum), zero at t=0.
    d_bid = torch.zeros_like(bid_sum)
    d_ask = torch.zeros_like(ask_sum)
    if bid_sum.shape[1] > 1:
        d_bid[:, 1:] = bid_sum[:, 1:] - bid_sum[:, :-1]
        d_ask[:, 1:] = ask_sum[:, 1:] - ask_sum[:, :-1]
    ofi_norm = (d_bid - d_ask) / denom

    return torch.stack([imbalance, ofi_norm], dim=-1)


def _fixed_tree_sum(x: torch.Tensor) -> torch.Tensor:
    """Reduce last dimension (power-of-two length) via an explicit binary tree."""
    cur = x
    while cur.shape[-1] > 1:
        cur = cur[..., 0::2] + cur[..., 1::2]
    return cur.squeeze(-1)


def discover_local_proofmark_certs(repo_root: str | Path | None = None) -> dict[str, Path]:
    """Locate sibling ``proofmark`` certificate files if present (Wave 2 optional seam)."""
    base = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    sibling = base.parent / "proofmark"
    found: dict[str, Path] = {}
    if not sibling.is_dir():
        return found
    for kernel_id in EXPECTED_KERNELS:
        matches = list(sibling.rglob(f"{kernel_id}.proofmark.json"))
        if matches:
            found[kernel_id] = matches[0]
    return found
