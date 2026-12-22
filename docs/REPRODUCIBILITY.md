# Reproducibility — `chronicle-impact`

Every local verification result is deterministic, offline, and costs `$0` in cloud spend.

## Fresh-Clone Verification Gate

```bash
git clone https://github.com/david-engelmann/chronicle-impact.git
cd chronicle-impact
git config core.hooksPath .githooks
./scripts/verify_gate.sh
```

If Homebrew exposes a broken LLVM/rustc earlier on `PATH` on macOS, prepend rustup's bin directory first:

```bash
export PATH="$HOME/.cargo/bin:$PATH"
./scripts/verify_gate.sh
```

## Building the Native PyO3 Extension & Regenerating Fixtures

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/maturin develop --release

# Fixed seed used for all published synthetic benchmarks & web fixture
.venv/bin/chronicle-impact benchmark --days 25 --seed 20261222
.venv/bin/chronicle-impact regret-matrix --days 25 --seed 20261222
.venv/bin/chronicle-impact toxicity --seed 20261222
.venv/bin/chronicle-impact export-arrow --steps 120 --seed 20261222 --out /tmp/twin_paths.arrow
.venv/bin/chronicle-impact export-web-data --days 25 --seed 20261222 --out web/public/data/report.json
```

## Hardware & Validation Scope

- Local development and CI measurements run on **CPU only** (Apple Silicon arm64 and GitHub-hosted `ubuntu-latest` / `macos-latest`) using deterministic synthetic ground-truth fixtures (`seed = 20261222`, `20` warmup days + `25` held-out evaluation days).
- **NVIDIA H100 / A10 GPU throughput, Triton associative-scan timings, and real Databento `.dbn.zst` equity MBO calibrations:** `pending Databricks validation`.
- `workload.yaml` stages the Express Serverless H100 job specification (with `/Volumes` -> `/tmp` NVMe staging and `timeout_minutes <= 240`), but is never invoked automatically.
