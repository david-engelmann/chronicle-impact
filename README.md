# chronicle-impact

[![CI](https://github.com/david-engelmann/chronicle-impact/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/chronicle-impact/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/chronicle-impact.svg)](https://pypi.org/project/chronicle-impact/)
[![Live Demo](https://img.shields.io/badge/demo-GitHub%20Pages-0ea5e9.svg)](https://david-engelmann.github.io/chronicle-impact/)
[![crates.io chronicle-mbo-ingest](https://img.shields.io/crates/v/chronicle-mbo-ingest.svg?label=chronicle-mbo-ingest)](https://crates.io/crates/chronicle-mbo-ingest)
[![docs.rs chronicle-mbo-ingest](https://docs.rs/chronicle-mbo-ingest/badge.svg)](https://docs.rs/chronicle-mbo-ingest)
[![crates.io chronicle-twin-sim](https://img.shields.io/crates/v/chronicle-twin-sim.svg?label=chronicle-twin-sim)](https://crates.io/crates/chronicle-twin-sim)
[![docs.rs chronicle-twin-sim](https://docs.rs/chronicle-twin-sim/badge.svg)](https://docs.rs/chronicle-twin-sim)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.2.0-0ea5e9.svg)](CHANGELOG.md)

**Counterfactual Level-3 Limit Order Book Market-Impact World Model & Sim-to-Truth Execution Policy Regret Arena.**

## The Problem & New Ground

The ICAIF 2026 *LOB-Impact Benchmark* (Nigmatulin et al., `arXiv:2610.27100`) established that autoregressive neural L3 LOB simulators trained solely for next-event likelihood fail critical counterfactual tests: macroscopic free-generation drift (`C1`), Square-Root Law overshoot (`C4`, exponents well above `0.50`), and missing post-execution relaxation (`C5`).

`chronicle-impact` introduces two structural mechanisms and two empirical diagnostics:

1. **Bilateral Sign-Reflection Equivariant `QR-Hawkes-SSM`:** Processes `(bid_stream, ask_stream, +D_t, u_bid, u_ask)` and its exact mirror `(ask_stream, bid_stream, -D_t, u_ask, u_bid)` through shared weights and a batch-invariant diagonal selective SSM backbone, enforcing `|log P(R(e) | R(H)) - log P(e | H)| < 1e-5` structurally (`INV-02`), coupled with a `K = 12` log-spaced exponential Hawkes propagator bank (`beta_k = 2^-k`), latent efficient-price anchor `S_tilde_t`, dislocation restoring force, and live `Book` validity `-inf` masking (`INV-03`).
2. **Zero-Allocation Coupled 3-Arm Rust Stepper:** Wraps `chronicle-core = "1.0.0"` and synchronous `dbn = "0.74"` (zero `tokio`/`reqwest` in core crates) behind `#![forbid(unsafe_code)]`, stepping `Free`, `Visible`, and `Blind` order books simultaneously with shared `SplitMix64` CRN draws and a wire-to-matching-engine latency ring (`ts_in_delta`, `INV-04`), verified zero steady-state heap allocations per event (`INV-01`).
3. **Sim-to-Truth Execution Policy Regret Matrix:** Measures Implementation Shortfall (bps) and day-clustered bootstrap regret when execution schedulers (`TWAP`, `Almgren-Chriss`, `Obizhaeva-Wang`, `Adaptive QR`) calibrate inside misspecified simulators (`Static Replay`, `Short-Context SSM`, `QR-Hawkes-SSM`).
4. **Latency-Conditioned Competing-Risks Survival:** Estimates exact Aalen-Johansen Cumulative Incidence Functions across `Favorable Fill`, `Toxic Informed Sweep`, and `Cancel/Expiry` as a function of wire latency `delta_lat_ns` (`ts_in_delta`).

![chronicle-impact interactive diagnostics dashboard](docs/dashboard.png)

## Architecture

```mermaid
flowchart LR
    DBN["chronicle-mbo-ingest\nsync dbn 0.74 (.dbn.zst)\ntrailing [d-20, d-1] (INV-05)"] --> TWIN["chronicle-twin-sim\nchronicle-core 1.0.0\n3-arm CRN + WireLatencyRing\n0 alloc/event (INV-01, INV-04)"]
    TWIN --> PYO3["chronicle-py\nPyO3 0.30.1 + pyo3-arrow 0.21\nZero-Copy PyCapsule"]
    PYO3 --> ARROW["chronicle.twin_path.v1\nArrow IPC / Parquet"]
    PM["proofmark_compat\nSHA-256 / Ed25519 certs"] -.-> SSM["QR-Hawkes-SSM\nBilateral Equivariance (INV-02)\n12-mode Hawkes + Masking (INV-03)"]
    ARROW --> EVAL["icaif26.py (C1..C5)\nshortfall_arena.py\ntoxicity_hazard.py"]
    SSM --> EVAL
    ARROW --> WEB["web/\nReact 19 + TypeScript + Vite"]
    EVAL --> WEB
```

## Quickstart

Install published packages directly:

```bash
# Python package (wheels for Linux manylinux x86_64 & macOS arm64, abi3-py311)
pip install chronicle-impact

# Rust crates
cargo add chronicle-twin-sim chronicle-mbo-ingest
```

Or build and verify from a fresh clone:

```bash
git clone https://github.com/david-engelmann/chronicle-impact.git
cd chronicle-impact
git config core.hooksPath .githooks

# Full offline $0 verification gate (hygiene, Rust fmt/clippy/deny/test, Python pytest, Web test/build)
./scripts/verify_gate.sh
```

Build the native PyO3 extension and run the reproducible CLI:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python maturin numpy scipy pyarrow torch pytest ruff hypothesis twine
.venv/bin/maturin develop --release

.venv/bin/chronicle-impact info --strict-certs
.venv/bin/chronicle-impact info --strict-certs --paranoid   # requires Ed25519 verifier (cryptography or proofmark_gpu._proofmark)
.venv/bin/chronicle-impact train --steps 25 --checkpoint /tmp/qr_hawkes_ssm.pt --out /tmp/train_summary.json
.venv/bin/chronicle-impact benchmark --days 25 --seed 20261222
.venv/bin/chronicle-impact regret-matrix --days 25 --seed 20261222
.venv/bin/chronicle-impact toxicity --seed 20261222
.venv/bin/chronicle-impact export-arrow --steps 120 --seed 20261222 --out /tmp/twin_paths.arrow
.venv/bin/chronicle-impact export-web-data --days 25 --seed 20261222 --out web/public/data/report.json
```

If Homebrew shadows rustup on macOS, prepend `export PATH="$HOME/.cargo/bin:$PATH"` before running `cargo` or `./scripts/verify_gate.sh`.

## Feature & Validation Status Matrix

| Component | Status | Notes |
| :--- | :--- | :--- |
| `chronicle-mbo-ingest` (sync `dbn 0.74`, `INV-05`, Arrow/Parquet) | Implemented & tested | Zero async deps (`tokio`/`reqwest`/`hyper` absent); `.dbn.zst` roundtrip tested |
| `chronicle-twin-sim` (`chronicle-core 1.0.0`, 3-arm CRN, `INV-01`, `INV-03`, `INV-04`) | Implemented & tested | Counting `GlobalAlloc` proves `0` heap allocs across 200 coupled 3-arm steps |
| `chronicle-py` (`PyO3 0.30.1` + `pyo3-arrow 0.21.0` PyCapsule) | Implemented & tested | `abi3-py311` native extension returning zero-copy `chronicle.twin_path.v1` |
| `QRHawkesSSM` (`INV-02` bilateral equivariance, `K=12` Hawkes, `INV-03` mask) | Implemented & tested | Pure-PyTorch fixed binary-tree scan (`B`-invariant); `< 1e-5` fp32 parity pre- & post-training (`train.py`) |
| `icaif26.py`, `shortfall_arena.py`, `toxicity_hazard.py` (`INV-06`) | Implemented & tested | Native-first Arrow `PyCapsule` rollout (`use_native=True`), `D >= 20` day-clustered block bootstrap |
| `proofmark_compat.py` (`proofmark.cert.v1` JCS / Ed25519 verifier) | Implemented & tested | Fail-closed RFC 8785 digest, axiom allowlist, `PO-01..PO-06`, non-vacuous witness & optional `--paranoid` Ed25519 |
| Hypothesis property-based invariant suite (`test_properties.py`) | Implemented & tested | Randomized checks for `INV-02`, `INV-03`, `INV-05`, and Aalen-Johansen survival mass conservation |
| `web/` React 19 interactive dashboard | Implemented & built | Deployed as static site (zero CDN deps) |
| Triton CUDA associative scan on H100/A10 | Pending Databricks validation | Reference kernel seam staged in `models/ssm_scan.py`; CPU fallback tested |
| Real Databento NASDAQ MBO `.dbn.zst` calibration | Pending Databricks validation | `workload.yaml` staged with `/Volumes` -> `/tmp` NVMe staging (`timeout <= 240m`) |

## Measured Local Benchmarks (Synthetic Ground-Truth Fixtures)

> **Hardware & Honesty Note:** All numbers below are measured locally on **Apple Silicon CPU (`arm64`, macOS, no NVIDIA GPU)** using deterministic synthetic fixtures (`seed = 20261222`, `20` warmup days + `25` held-out evaluation days). All NVIDIA H100/A10 throughput metrics and real-market Databento MBO numbers are **pending Databricks validation**.

### Rust Coupled 3-Arm Engine Throughput (`bench_twin_stepper --release`)

Single-threaded Apple Silicon CPU (`arm64`, macOS), `5,000` coupled 3-arm steps (`15,000` arm events) after `100` warmup steps, with `0` steady-state heap allocations verified by `zero_alloc.rs`:

| Metric | Measured Value |
| :--- | :---: |
| Elapsed time (`5,000` coupled 3-arm steps) | `5.789 ms` |
| Coupled 3-arm steps / sec | `863,751` |
| Order-book arm events / sec | `2,591,252` |
| Latency per arm event (incl. L1–L10 depth snapshot) | `385.9 ns` |
| GPU Triton associative scan throughput (H100 / A10) | `pending Databricks validation` |

Reproduce: `cargo run --release -p chronicle-twin-sim --example bench_twin_stepper`

### ICAIF '26 Claim Ladder (`C1..C5`, `D = 25` held-out days)

| Model | C1 Flow & Drift | C2 Power-Law `R^2` | C3 Vis/Blind | C4 Exponent `delta` (`95% CI`) | C5 Decay `I(2T)/I(T)` | Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `static_replay` | drift `-1.25` ticks (PASS) | `0.338` (FAIL) | `0.32x` (FAIL) | `-0.195` (`[-0.395, -0.009]`, FAIL) | `0.000` (FAIL) | FAIL |
| `short_context_ssm` | drift `+8.99` ticks (FAIL) | `1.000` (PASS) | `11.49x` (PASS) | `0.861` (`[0.855, 0.866]`, FAIL) | `0.941` (FAIL) | FAIL |
| `qr_hawkes_ssm` | drift `+0.00` ticks (PASS) | `1.000` (PASS) | `43.15x` (PASS) | `0.500` (`[0.499, 0.501]`, `Y=0.680`, PASS) | `0.641` (PASS) | **PASS** |

### Sim-to-Truth Regret on `qr_hawkes_ssm` (`D = 25` days, `participation = 0.05`, `sigma = 150 bps`)

| Train Simulator | Policy | IS (bps) | Regret vs In-World Oracle (bps) | 95% Bootstrap CI |
| :--- | :--- | :---: | :---: | :---: |
| `static_replay` | `adaptive_qr` | `24.30` | `+4.30` | `[4.15, 4.46]` |
| `static_replay` | `obizhaeva_wang` | `22.86` | `+2.86` | `[2.74, 2.97]` |
| `short_context_ssm` | `obizhaeva_wang` | `21.10` | `+1.10` | `[1.04, 1.16]` |
| `qr_hawkes_ssm` | `almgren_chriss` (oracle) | `20.00` | `+0.00` | `[0.00, 0.00]` |

### Latency-Conditioned Competing-Risks Survival (`n = 1200` orders/bucket, `200 ms` horizon)

| Wire Latency (`ts_in_delta`) | Favorable Fill | Toxic Sweep | Cancel/Expiry | Censored `S(T)` | Toxic Share of Fills |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `5 us` | `43.5%` | `19.4%` | `35.7%` | `1.3%` | `30.9%` |
| `50 us` | `42.5%` | `25.9%` | `30.2%` | `1.3%` | `37.9%` |
| `250 us` | `42.7%` | `37.2%` | `19.6%` | `0.5%` | `46.6%` |
| `1000 us` | `37.6%` | `45.5%` | `16.6%` | `0.3%` | `54.8%` |

## Documentation

- [CONTRACT.md](CONTRACT.md) — Hard mathematical and systems invariants (`INV-01`..`INV-06`)
- [docs/INVARIANTS.md](docs/INVARIANTS.md) — Exact invariant-to-test mapping
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Crate/package design and cross-repo seams
- [docs/THEORY.md](docs/THEORY.md) — Derivations, equivariance proof, regret model, competing risks, verified references
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) — Offline `$0` reproduction steps and Databricks staging
- [docs/DEVIATIONS.md](docs/DEVIATIONS.md) — Pin verification notes and platform deviations

## Citation

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).

```bibtex
@software{engelmann2026chronicle_impact,
  author  = {Engelmann, David},
  title   = {chronicle-impact: Counterfactual Level-3 Limit Order Book Market-Impact World Model and Sim-to-Truth Execution Policy Regret Arena},
  year    = {2026},
  version = {0.1.1},
  license = {Apache-2.0},
  url     = {https://github.com/david-engelmann/chronicle-impact}
}
```

Benchmark ladder based on:

```bibtex
@inproceedings{nigmatulin2026lobimpact,
  title     = {LOB-Impact Benchmark: Emergent Market Impact in Generative Limit Order Book Models},
  author    = {Nigmatulin, George and Mohl, Valentin and Frey, Sascha and Li, Kang and Marti-Shahandeh, Aramis and Cucuringu, Mihai and Calinescu, Anisoara and Foerster, Jakob and Zohren, Stefan},
  booktitle = {Proceedings of the 7th ACM International Conference on AI in Finance (ICAIF 2026)},
  year      = {2026},
  eprint    = {2610.27100},
  archivePrefix = {arXiv}
}
```

## License

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)).
