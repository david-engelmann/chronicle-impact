"""Cross-repo ``proofmark`` certificate verification and batch-invariant kernel hooks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

CERT_SCHEMA_VERSION = "proofmark.cert.v1"
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
REQUIRED_OBLIGATIONS = ("PO-01", "PO-02", "PO-03", "PO-04", "PO-05", "PO-06")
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
    obligations_passed: tuple[str, ...] = ()
    axioms_used: tuple[str, ...] = ()
    sm_target: str | None = None
    tree_depth: int | None = None
    payload_jcs_sha256: str | None = None


class CertificateVerificationError(RuntimeError):
    """Raised when a ``proofmark`` certificate fails integrity checks."""


def sha256_bytes(payload: bytes) -> str:
    """Return lowercase hex SHA-256 digest of ``payload``."""
    return hashlib.sha256(payload).hexdigest()


def canonicalize_json(obj: Any) -> str:
    """Return RFC 8785 canonical JSON representation for ASCII certificate payloads."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _verify_ed25519_signature(
    *,
    cert_text: str,
    kernel_id: str,
    signed_bytes: bytes,
    sig_hex: str | None,
    pub_hex: str | None,
    ptx_text: str | None,
    cert_path: Path,
) -> None:
    if not sig_hex or not pub_hex:
        raise CertificateVerificationError(
            f"strict signature verification requested but {cert_path} lacks Ed25519 fields"
        )
    try:
        from proofmark_gpu._proofmark import verify_certificate as native_verify
    except ImportError:
        native_verify = None

    if native_verify is not None:
        try:
            native_verify(cert_text, ptx_text)
            return
        except Exception as exc:
            raise CertificateVerificationError(
                f"native Ed25519 verification failed for {kernel_id!r}: {exc}"
            ) from exc

    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as exc:
        raise CertificateVerificationError(
            "Ed25519 verification requires either 'proofmark_gpu._proofmark' "
            "or the optional 'cryptography' package"
        ) from exc
    pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(str(pub_hex)))
    try:
        pub.verify(bytes.fromhex(str(sig_hex)), signed_bytes)
    except Exception as exc:
        raise CertificateVerificationError(
            f"Ed25519 signature invalid for {kernel_id!r}"
        ) from exc


def _verify_nested_cert_v1(
    raw: dict[str, Any],
    cert_text: str,
    cert_path: Path,
    kernel_source_path: str | Path | None,
    *,
    strict_sig: bool,
) -> KernelCertificate:
    payload = raw["payload"]
    schema = str(payload.get("schema", ""))
    if schema != CERT_SCHEMA_VERSION:
        raise CertificateVerificationError(
            f"unsupported certificate schema: {schema!r} (expected {CERT_SCHEMA_VERSION!r})"
        )

    kernel_id = str(payload.get("kernel_id", ""))
    expected_digest = str(payload.get("ptx_sha256") or payload.get("source_hash") or "").lower()
    if not kernel_id or not expected_digest:
        raise CertificateVerificationError(
            "certificate payload missing kernel_id or ptx_sha256/source_hash"
        )

    axioms_raw = payload.get("axioms_used", [])
    if not isinstance(axioms_raw, list):
        raise CertificateVerificationError("certificate axioms_used must be a list")
    for ax in axioms_raw:
        if ax not in ALLOWED_AXIOMS:
            raise CertificateVerificationError(f"forbidden axiom in certificate: {ax!r}")

    obligations_raw = payload.get("obligations_passed", [])
    if not isinstance(obligations_raw, list):
        raise CertificateVerificationError("certificate obligations_passed must be a list")
    passed_set = set(obligations_raw)
    for req in REQUIRED_OBLIGATIONS:
        if req not in passed_set:
            raise CertificateVerificationError(f"missing required obligation: {req}")

    witness = payload.get("precondition_witness")
    if not isinstance(witness, dict):
        raise CertificateVerificationError("certificate missing precondition_witness object")
    try:
        wb = int(witness["b"])
        wm = int(witness["m"])
        wn = int(witness["n"])
        wk = int(witness["k"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CertificateVerificationError(
            "precondition_witness missing integer b/m/n/k fields"
        ) from exc
    if not (
        wb > 0
        and wm > 0
        and wn > 0
        and wk > 0
        and wb % 4 != 0
        and wm % 16 != 0
        and wn % 16 != 0
        and wk % 16 != 0
    ):
        raise CertificateVerificationError(
            "precondition_witness fails non-vacuity/non-divisibility predicate"
        )
    actual_w_hash = sha256_bytes(canonicalize_json(witness).encode("utf-8"))
    expected_w_hash = str(payload.get("precondition_witness_hash", "")).lower()
    if not expected_w_hash or actual_w_hash != expected_w_hash:
        raise CertificateVerificationError("precondition_witness SHA-256 hash mismatch")

    canonical = canonicalize_json(payload)
    actual_jcs_digest = sha256_bytes(canonical.encode("utf-8"))
    expected_jcs_digest = str(raw.get("payload_jcs_sha256", "")).lower()
    if not expected_jcs_digest or actual_jcs_digest != expected_jcs_digest:
        raise CertificateVerificationError(
            f"RFC 8785 payload SHA-256 digest mismatch for {kernel_id!r}"
        )

    ptx_text: str | None = None
    if kernel_source_path is not None:
        kpath = Path(kernel_source_path)
        if not kpath.is_file():
            raise CertificateVerificationError(f"kernel source not found: {kpath}")
        raw_bytes = kpath.read_bytes()
        actual_digest = sha256_bytes(raw_bytes)
        if actual_digest != expected_digest:
            raise CertificateVerificationError(
                f"SHA-256 mismatch for {kernel_id!r}: "
                f"expected {expected_digest}, got {actual_digest}"
            )
        ptx_text = raw_bytes.decode("utf-8", errors="replace")

    sig_hex = raw.get("signature_hex")
    pub_hex = raw.get("public_key_hex")
    if strict_sig:
        _verify_ed25519_signature(
            cert_text=cert_text,
            kernel_id=kernel_id,
            signed_bytes=canonical.encode("utf-8"),
            sig_hex=str(sig_hex) if sig_hex is not None else None,
            pub_hex=str(pub_hex) if pub_hex is not None else None,
            ptx_text=ptx_text,
            cert_path=cert_path,
        )

    tree_depth_raw = payload.get("tree_depth")
    sm_target_raw = payload.get("sm_target")
    return KernelCertificate(
        kernel_id=kernel_id,
        schema_version=schema,
        kernel_sha256=expected_digest,
        tree_topology=str(payload.get("tree_signature", "")),
        certified=True,
        signature_hex=str(sig_hex) if sig_hex is not None else None,
        public_key_hex=str(pub_hex) if pub_hex is not None else None,
        obligations_passed=tuple(str(o) for o in obligations_raw),
        axioms_used=tuple(str(a) for a in axioms_raw),
        sm_target=str(sm_target_raw) if sm_target_raw is not None else None,
        tree_depth=int(tree_depth_raw) if tree_depth_raw is not None else None,
        payload_jcs_sha256=expected_jcs_digest,
    )


def verify_certificate_file(
    cert_path: str | Path,
    kernel_source_path: str | Path | None = None,
    *,
    require_signature: bool = False,
    paranoid: bool = False,
) -> KernelCertificate:
    """Verify a ``.proofmark.json`` digest (and optional Ed25519 signature).

    Supports both the canonical nested ``proofmark.cert.v1`` envelope emitted by
    ``proofmark-cert`` (enforcing RFC 8785 JCS digest, axiom allowlist,
    ``PO-01..PO-06`` obligations, and non-vacuous ``precondition_witness``) and
    the legacy flat certificate dictionary format.
    """
    cpath = Path(cert_path)
    if not cpath.is_file():
        raise CertificateVerificationError(f"certificate file not found: {cpath}")

    strict_sig = require_signature or paranoid
    cert_text = cpath.read_text(encoding="utf-8")
    raw: dict[str, Any] = json.loads(cert_text)

    if "payload" in raw and isinstance(raw["payload"], dict):
        return _verify_nested_cert_v1(
            raw,
            cert_text,
            cpath,
            kernel_source_path,
            strict_sig=strict_sig,
        )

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
    if strict_sig:
        signed_payload = f"{kernel_id}:{expected_digest}:{tree_topology}".encode("ascii")
        _verify_ed25519_signature(
            cert_text=cert_text,
            kernel_id=kernel_id,
            signed_bytes=signed_payload,
            sig_hex=str(sig_hex) if sig_hex is not None else None,
            pub_hex=str(pub_hex) if pub_hex is not None else None,
            ptx_text=None,
            cert_path=cpath,
        )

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
        matches = sorted(sibling.rglob(f"{kernel_id}.proofmark.json"))
        if matches:
            found[kernel_id] = matches[0]
    return found


def verify_discovered_proofmark_certs(
    repo_root: str | Path | None = None,
    *,
    paranoid: bool = False,
) -> dict[str, KernelCertificate]:
    """Discover and fail-closed verify sibling ``proofmark`` certificates."""
    found = discover_local_proofmark_certs(repo_root)
    verified: dict[str, KernelCertificate] = {}
    for kernel_id, cert_path in found.items():
        verified[kernel_id] = verify_certificate_file(cert_path, paranoid=paranoid)
    return verified
