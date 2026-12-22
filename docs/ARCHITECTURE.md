# Architecture — `chronicle-impact`

`chronicle-impact` separates deterministic, zero-allocation Level-3 limit order book simulation in safe Rust from bilateral equivariant neural modeling, statistical evaluation, and interactive visualization.

```mermaid
flowchart LR
    subgraph Ingest["Rust: chronicle-mbo-ingest (#![forbid(unsafe_code)])"]
        DBN["Sync DBN 0.74 (.dbn.zst)\n1e-9 fixed-point + ts_in_delta"]
        NORM["Trailing Normalizer\nstrict [d-20, d-1] (INV-05)"]
        RNG["SplitMix64 CRN\nDeterministic PRNG"]
    end

    subgraph Sim["Rust: chronicle-twin-sim (#![forbid(unsafe_code)])"]
        CORE["BookEngine Adapter\nchronicle-core 1.0.0"]
        MASK["ValidityMask\n-inf masking (INV-03)"]
        LAT["WireLatencyRing\nts_in_delta delay"]
        TWIN["3-Arm Coupled Stepper\nFree | Visible | Blind (INV-04)"]
        HWS["12-mode Hawkes Bank\nS_tilde_t + D_t"]
    end

    subgraph Bridge["Rust -> Python Zero-Copy"]
        PYO3["chronicle-py\nPyO3 0.30.1 + pyo3-arrow 0.21"]
        ARROW["chronicle.twin_path.v1\nArrow IPC / PyCapsule"]
    end

    subgraph Py["Python 3.12+ Package: chronicle_impact"]
        SSM["QR-Hawkes-SSM\nBilateral Equivariance (INV-02)"]
        PM["proofmark_compat\nSHA-256 / Ed25519 cert check"]
        HARNESS["icaif26.py\nC1..C5 + Day-Clustered Bootstrap (INV-06)"]
        ARENA["shortfall_arena.py\nSim-to-Truth Policy Regret Matrix"]
        TOX["toxicity_hazard.py\nAalen-Johansen Competing Risks"]
    end

    subgraph UI["Static Web App: web/"]
        REACT["React 19 + TypeScript + Vite\nSVG Diagnostics Dashboard"]
    end

    DBN --> TWIN
    NORM --> HARNESS
    RNG --> TWIN
    CORE --> TWIN
    MASK --> TWIN
    LAT --> TWIN
    HWS --> TWIN
    TWIN --> PYO3
    PYO3 --> ARROW
    PM -.-> SSM
    SSM --> HARNESS
    ARROW --> HARNESS
    ARROW --> REACT
    HARNESS --> ARENA
    HARNESS --> TOX
    ARENA --> REACT
    TOX --> REACT
```

## Layer Breakdown

### 1. `crates/chronicle-mbo-ingest` (`edition = "2024"`, `#![forbid(unsafe_code)]`)
- **DBN ingestion (`dbn_reader.rs`, `mbo.rs`):** Wraps `dbn = "0.74"` with `default-features = false, features = ["zstd"]` so no async runtime (`tokio`, `reqwest`, `hyper`) enters core crates. Decodes `.dbn` and `.dbn.zst` files synchronously, preserving exact `1e-9` fixed-point prices and `ts_in_delta` wire-to-matching-engine deltas.
- **Causal normalizers (`normalizer.rs`):** Computes `(ADV, sigma_d, v_med, intraday_profile)` for day `d` strictly from `[d - window, d - 1]`. Rejects missing warmup days, duplicates, length mismatches, and non-positive values.
- **Canonical Arrow contract (`arrow_schema.rs`):** Implements `chronicle.twin_path.v1` with non-nullable fields `ts_event_ns`, `arm_id`, `mid_px_1e9`, `efficient_px_1e9`, `bid_depth_l1_l10: FixedSizeList<Int64, 10>`, `ask_depth_l1_l10: FixedSizeList<Int64, 10>`, and `child_fill_qty`. Writes both Arrow IPC stream files and Zstd-compressed Parquet files.
- **Deterministic PRNG & fixtures (`rng.rs`, `synthetic.rs`):** Shared `SplitMix64` generator plus offline synthetic MBO and daily-history builders for `$0` CI validation.

### 2. `crates/chronicle-twin-sim` (`edition = "2024"`, `#![forbid(unsafe_code)]`)
- **`BookEngine` adapter (`book_engine.rs`):** Wraps `chronicle-core = "1.0.0"` (fixed-capacity SoA arena, hierarchical level bitmaps, atomic preflight) behind reusable scratch buffers supporting `Add`, `Cancel`, `Modify` (FIFO-preserving qty decrease, priority-losing qty increase or price change), `Iceberg`, `PostOnly`, `Ioc`, and `Fok`.
- **Live validity bitmask (`ValidityMask`):** Derives cancel, `PostOnly`, positive-size, and queue-quantile masks from live `Book` state and writes `f32::NEG_INFINITY` directly into logits before sampling (`INV-03`).
- **`WireLatencyRing` (`latency_ring.rs`):** Fixed-capacity circular buffer delaying child slices by `ts_in_delta_ns` without allocating.
- **`HawkesSsmState` (`hawkes_ssm.rs`):** Zero-allocation `K = 12` log-spaced exponential propagator bank (`beta_k = 2^-k`) paired with latent permanent efficient-price anchor `S_tilde_t` and effective dislocation `D_t`.
- **`TwinStepper` (`twin_stepper.rs`):** Steps `Free`, `Visible`, and `Blind` arms simultaneously using shared `SplitMix64` Gumbel-Max draws (`INV-04`), writing directly into caller-owned `[TwinStepRecord]` slices. Verified by a custom counting `GlobalAlloc` integration test (`tests/zero_alloc.rs`, `INV-01`). Parallel batch execution across seeds uses `rayon`.

### 3. `crates/chronicle-py` (PyO3 `0.30.1` + `pyo3-arrow` `0.21.0`)
- Exposes `chronicle_impact._native` with `abi3-py311` compatibility.
- Transfers `chronicle.twin_path.v1` `RecordBatch` values across Rust -> Python zero-copy via the Apache Arrow `PyCapsule` interface.
- Keeps `extension-module` as an explicit feature enabled by `maturin` so `cargo test --workspace` runs cleanly without linking `libpython` on macOS.

### 4. `python/chronicle_impact/`
- `models/ssm_scan.py`: Batch-invariant fixed binary-tree Hillis-Steele associative scan (`selective_ssm_associative_scan`) in pure PyTorch with a Triton CUDA kernel seam ready for H100/A10 execution (`pending Databricks validation`).
- `models/qr_hawkes_ssm.py`: Bilateral sign-reflection equivariant `QRHawkesSSM` module (`INV-02`), live `BookValidityMask` (`INV-03`), `K = 12` Hawkes bank, dislocation modulation, and Gumbel-Max sampling.
- `models/baselines.py`: Reduced-form impact physics (`STATIC_REPLAY`, `SHORT_CONTEXT_SSM`, `QR_HAWKES_SSM`) for ablation and regret comparisons.
- `proofmark_compat.py`: SHA-256 and optional Ed25519 certificate verifier for sibling `proofmark` exports (`selective_ssm_associative_scan` and `rolling_lob_ofi_imbalance`), plus batch-invariant pure-PyTorch `rolling_lob_ofi_imbalance`.
- `icaif26.py`: Exact 3-arm CRN harness, trailing `[d-20, d-1]` normalizers (`INV-05`), antisymmetrized buy/sell pairing, day-clustered block bootstrap (`INV-06`), and `C1..C5` pass/fail checks.
- `shortfall_arena.py`: Sim-to-Truth Execution Policy Regret Matrix across `{TWAP, Almgren-Chriss, Obizhaeva-Wang, Adaptive QR}` x `{Static Replay, Short-Context SSM, QR-Hawkes-SSM}`.
- `toxicity_hazard.py`: Exact Aalen-Johansen competing-risks cumulative incidence estimator across wire latencies (`delta_lat_ns`).
- `cli.py`: Reproducible CLI (`info`, `benchmark`, `regret-matrix`, `toxicity`, `export-arrow`, `export-web-data`).

### 5. `web/` (React 19 + TypeScript + Vite)
- Pure client-side static dashboard reading `./data/report.json` (`base: "./"` for GitHub Pages subpath hosting).
- Renders zero-CDN inline SVG visualizations for C1..C5 log-log impact curves, 3-arm twin trajectories, the interactive Policy Regret Matrix, and latency-conditioned competing-risks survival curves.

## Cross-Repository Seams
1. **`proofmark` -> `chronicle-impact`:** `proofmark_compat.py` validates `.proofmark.json` SHA-256 digests (and Ed25519 signatures when `require_signature=True`). Live sibling certificate generation belongs to Wave 2.
2. **`chronicle-impact` -> `panegrid`:** Both Rust (`arrow_schema.rs`) and Python (`arrow_schema.py`) emit identical `chronicle.twin_path.v1` Arrow IPC streams and zero-copy `PyCapsule` batches.
3. **`backsplice` -> `chronicle-impact`:** `chronicle-py` provides a clean real `PyO3 0.30.1` + `pyo3-arrow 0.21.0` boundary ready for cross-FFI unwinding audits.
