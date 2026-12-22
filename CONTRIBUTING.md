# Contributing to `chronicle-impact`

Thank you for contributing to `chronicle-impact`!

## Development Setup

1. Clone the repository and activate the pre-commit hook:
   ```bash
   git clone https://github.com/david-engelmann/chronicle-impact.git
   cd chronicle-impact
   git config core.hooksPath .githooks
   ```
2. Install toolchains:
   - Rust (`edition = "2024"`, rustup toolchain `>= 1.90`, `rustfmt`, `clippy`, optional `cargo-deny`)
   - Python `3.12+` with `uv`
   - Node.js `22+` with `pnpm` (for `web/`)
3. Run the full verification gate:
   ```bash
   ./scripts/verify_gate.sh
   ```

## Standards

- License: all contributions are licensed under Apache-2.0.
- Rust core crates (`chronicle-mbo-ingest`, `chronicle-twin-sim`) enforce `#![forbid(unsafe_code)]`, `edition = "2024"`, ASCII-only source, zero warnings under `cargo clippy --workspace --all-targets -- -D warnings`, and zero steady-state heap allocations on the coupled 3-arm event step.
- Do not bypass `.githooks/pre-commit` (`--no-verify` is prohibited).
- Every change touching a `CONTRACT.md` invariant must update its test mapping in `docs/INVARIANTS.md`.
- Never report projected GPU numbers as measured results; label unrun GPU benchmarks `pending Databricks validation`.

## Commit & Pull Request Flow

- Use Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`).
- Keep PRs focused and include test output from `./scripts/verify_gate.sh`.
- Update `CHANGELOG.md` under `[Unreleased]` for user-visible changes.
