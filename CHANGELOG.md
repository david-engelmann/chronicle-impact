# Changelog

All notable changes to `chronicle-impact` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-24

### Added
- **Fail-closed `proofmark.cert.v1` verifier (`proofmark_compat.py`):** Supports the canonical nested `proofmark.cert.v1` envelope with RFC 8785 canonical JSON SHA-256 verification, Lean axiom allowlist (`propext`, `Classical.choice`, `Quot.sound`), `PO-01..PO-06` obligation enforcement, non-vacuous/non-divisible `precondition_witness` checks, and optional `--paranoid` Ed25519 verification via `proofmark_gpu._proofmark` or `cryptography`. Retains backward compatibility with legacy flat certificates.
- **End-to-end `QRHawkesSSM` training loop (`train.py` & `cli.py train`):** Deterministic AdamW calibration on synthetic L3 LOB sequences verifying monotonic NLL reduction, post-training `INV-02` bilateral reflection equivariance (`< 1e-5` in fp32), and checkpoint save/load roundtrips (`chronicle.qr_hawkes_ssm.ckpt.v1`). Wired into `workload.yaml`.
- **Native-first zero-copy `simulate_twin_path_table`:** Uses the Rust PyO3/`pyo3-arrow` `PyCapsule` stepper automatically when `_native` is installed (`use_native=True`), falling back seamlessly to the deterministic pure-Python stepper.
- **Hypothesis property-based test suite (`tests/test_properties.py`):** Randomized checks for `INV-02` reflection equivariance, `INV-03` validity masking + Gumbel-Max exclusion, `INV-05` causal normalizer non-leakage, and Aalen-Johansen competing-risks survival mass conservation.
- **README polish:** Added live PyPI badge, `pip install chronicle-impact` / `cargo add` quickstart, and CLI documentation for `train` and `info --paranoid`.

## [0.1.1] - 2026-12-22

### Added
- **Rust doctests & microbenchmark:** Runnable doctests in `chronicle-mbo-ingest` and `chronicle-twin-sim`, plus release-mode CPU throughput benchmark (`crates/chronicle-twin-sim/examples/bench_twin_stepper.rs`).
- **Web dashboard polish:** Added `ScheduleProfileChart` comparing calibrated 20-slice child-order weights across `Static Replay`, `Short-Context SSM`, and `QR-Hawkes-SSM` live per policy tab, inline SVG favicon, OpenGraph meta tags, and repository/release/docs footer.
- **README polish:** Added Live Demo and crates.io badges, measured Rust 3-arm CPU throughput table, and BibTeX citation block.
- **Test coverage:** Added Vitest assertions for `package_version` and unit-sum normalization across all 12 execution schedules.

### Fixed
- **Release workflow (`release.yml`):** Replaced `uv pip install --system` (rejected by externally-managed uv Python) with `PyO3/maturin-action@v1` for Linux `manylinux` and macOS `arm64` wheels and `uvx maturin` / `uvx twine check` for sdist validation.
- **Zero-warning `deny.toml`:** Removed unused `ISC`, `Unicode-DFS-2016`, `Zlib`, and `MPL-2.0` license allowances so `cargo deny check licenses advisories sources` passes with zero warnings.
- **GitHub Actions majors:** Upgraded `actions/checkout@v7`, `actions/setup-node@v7`, `pnpm/action-setup@v6`, `actions/upload-artifact@v7`, `actions/download-artifact@v8`, and `actions/deploy-pages@v5`.

## [0.1.0] - 2026-12-22

### Added
- **Rust core crates (`edition = "2024"`, `#![forbid(unsafe_code)]`):**
  - `chronicle-mbo-ingest`: synchronous `dbn = "0.74"` `.dbn.zst` reader/writer preserving `1e-9` fixed-point prices and `ts_in_delta`, strict trailing `[d-20, d-1]` causal normalizers (`INV-05`), `SplitMix64` PRNG, and canonical `chronicle.twin_path.v1` Arrow IPC + Parquet writers.
  - `chronicle-twin-sim`: zero-allocation `BookEngine` adapter over `chronicle-core = "1.0.0"` (`Add`, `Cancel`, FIFO-aware `Modify`, `Iceberg`, `PostOnly`, `Ioc`, `Fok`), live `ValidityMask` (`INV-03`), `WireLatencyRing` (`ts_in_delta`), 12-mode exponential Hawkes propagator bank + latent anchor `S_tilde_t`, coupled 3-arm (`Free`, `Visible`, `Blind`) CRN stepper (`INV-04`), `rayon` parallel batch runner, and counting `GlobalAlloc` zero-alloc proof (`INV-01`).
  - `chronicle-py`: PyO3 `0.30.1` + `pyo3-arrow` `0.21.0` `abi3-py311` native bindings exposing zero-copy Arrow `PyCapsule` batches and `.dbn.zst` fixture roundtrips.
- **Python package (`chronicle_impact`):**
  - Bilateral sign-reflection equivariant `QRHawkesSSM` (`INV-02`, exact zero-bias side head, `K=12` Hawkes bank, dislocation restoring force, `INV-03` `-inf` masking).
  - Batch-invariant fixed binary-tree Hillis-Steele associative scan (`selective_ssm_associative_scan`) with CPU PyTorch fallback and Triton CUDA kernel seam.
  - `proofmark_compat.py` certificate verifier (SHA-256 + optional Ed25519) and batch-invariant `rolling_lob_ofi_imbalance`.
  - `icaif26.py` 3-arm CRN harness and `C1..C5` claim ladder with day-clustered block bootstrap (`D >= 20`, `INV-06`).
  - `shortfall_arena.py` Sim-to-Truth Execution Policy Regret Matrix (`TWAP`, `Almgren-Chriss`, `Obizhaeva-Wang`, `Adaptive QR` x `Static Replay`, `Short-Context SSM`, `QR-Hawkes-SSM`).
  - `toxicity_hazard.py` latency-conditioned Aalen-Johansen competing-risks survival curves.
  - `cli.py` (`info`, `benchmark`, `regret-matrix`, `toxicity`, `export-arrow`, `export-web-data`).
- **Interactive Web Dashboard (`web/`):** React 19 + TypeScript + Vite static app displaying C1..C5 log-log impact curves, 3-arm twin paths, interactive Policy Regret Matrix heatmap, and competing-risks toxicity survival curves.
- **Documentation & Infrastructure:** `CONTRACT.md`, `docs/{ARCHITECTURE,THEORY,INVARIANTS,REPRODUCIBILITY,DEVIATIONS}.md`, `workload.yaml` (offline H100 spec), community files, GitHub Actions CI, Pages deployment, and tag-triggered release workflow.
