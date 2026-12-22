# Deviations & Engineering Decisions

This document records every difference between the original kickoff specification targets and the verified implementation.

## 1. Crate & Dependency Versions
- **`chronicle-core`:** Spec requested `0.3+` (checking local `/Users/david/personal/chronicle-lob` or crates.io). Local `/Users/david/personal/chronicle-lob` was absent; crates.io hosts `chronicle-core = "1.0.0"` (same repository `david-engelmann/chronicle-lob`, `MIT OR Apache-2.0`, zero dependencies, `#![forbid(unsafe_code)]`, native support for `Limit`, `Ioc`, `Fok`, `PostOnly`, `Iceberg`, and FIFO-preserving `amend_order`). We pinned `chronicle-core = "1.0.0"`.
- **`pyo3` `extension-module` feature:** `pyo3 = { version = "0.30.1", features = ["abi3-py311"] }` is enabled unconditionally in `crates/chronicle-py/Cargo.toml`, while `extension-module = ["pyo3/extension-module"]` is an explicit Cargo feature activated by `[tool.maturin]` in `pyproject.toml`. This prevents `libpython` undefined-symbol linker failures during `cargo test --workspace` on macOS while still producing proper `abi3` wheels via `maturin`.
- **`dbn = "0.74"`:** Used verbatim with `default-features = false, features = ["zstd"]`. Confirmed via `cargo tree` that zero `tokio`, `reqwest`, or `hyper` crates are pulled into `chronicle-mbo-ingest` or `chronicle-twin-sim`.
- **`arrow = "60.2"`, `parquet = "60.2"`, `pyo3-arrow = "0.21.0"`, `rayon = "1.11"`:** All verified on crates.io and used verbatim.
- **`deny.toml` allowances:** Added `"Unlicense"` (OSI-approved public-domain license used by `json-writer 0.4.0`, a transitive dependency of `dbn 0.74.0`) and documented two transitive informational unmaintained-crate advisories (`RUSTSEC-2026-0543` for `chrono 0.4.46` and `RUSTSEC-2026-0555` for `chrono-tz 0.10.4`) pulled by `arrow 60.2` / `pyo3 0.30.1` / `pyo3-arrow 0.21.0`, for which no safe upgrade exists yet. Zero vulnerability advisories are ignored.
- **Rust MSRV / Edition:** `edition = "2024"`, `rust-version = "1.100"` (required by `chronicle-core = "1.0.0"`).

## 2. Platform & GPU Realities
- **Apple Silicon CPU environment (no NVIDIA GPU):** Triton CUDA kernels cannot compile or execute locally. `python/chronicle_impact/models/ssm_scan.py` includes the exact reference Triton kernel string alongside an exact batch-invariant pure-PyTorch fixed binary-tree Hillis-Steele associative scan fallback used in local tests and CI. All H100/A10 figures are labeled `pending Databricks validation`.
- **Databricks spend ($0 rule):** `workload.yaml` is written and validated structurally only; no `databricks` commands were executed.

## 3. Offline Synthetic Fixtures vs. Licensed Market Data
- Real Databento NASDAQ MBO `.dbn.zst` files require paid data licenses and are not redistributed. Both Rust (`dbn_reader.rs` + `synthetic.rs`) and Python (`icaif26.py`, `shortfall_arena.py`, `toxicity_hazard.py`) exercise the real synchronous `.dbn.zst` codec and full `C1..C5`, Policy Regret Matrix, and Competing-Risks pipelines on deterministic synthetic ground-truth fixtures (`seed = 20261222`). Real-data empirical numbers remain `pending Databricks validation`.

## 4. Cross-Repo Seams (Wave 1 Isolation)
- Sibling repositories (`proofmark`, `panegrid`, `backsplice`) were not modified during Wave 1. `proofmark_compat.py` implements the SHA-256 + optional Ed25519 certificate verification seam and self-contained batch-invariant PyTorch fallbacks, while `arrow_schema.{rs,py}` emits the exact `chronicle.twin_path.v1` schema for `panegrid`.

## 5. Toolchain Note on Development Machine
- `/opt/homebrew/bin/rustc` on the local macOS build host had a broken `libz3.5.3.dylib` dynamic link; `~/.cargo/bin/rustc` (rustup `1.100.0`) works cleanly and is used for all local builds.

## 6. Web Tooling Pins
- `web/package.json` uses React `19`, Vite `6.2+`, `@vitejs/plugin-react` `4.5+`, TypeScript `5.8+`, and Vitest `3.1+` (rather than Vite 8 / TS 7 beta ecosystems) for broad ecosystem compatibility with Node 22/23 and GitHub Actions.
