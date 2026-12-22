# Engineering & Mathematical Contract — `chronicle-impact`

License: Apache-2.0

## Hard Invariants
1. **INV-01 (Safe Zero-Alloc Matching & Twin Stepper):** Pure Rust ingestion and twin-simulation crates (`chronicle-mbo-ingest`, `chronicle-twin-sim`) enforce `#![forbid(unsafe_code)]` (`edition = "2024"`) and perform zero steady-state heap allocations per order event across coupled 3-arm rollouts (verified via counting `GlobalAlloc`).
2. **INV-02 (Exact Bilateral Reflection Equivariance — Claim C1):** Under reflection operator `R` swapping bid/ask depth vectors, order-flow imbalance signs, trade signs, and tick offsets around midprice, the neural generator satisfies `|log P(R(e) | R(H)) - log P(e | H)| < 1e-5` in fp32, structuralizing zero free-generation drift.
3. **INV-03 (Live Book-Validity Logit Masking):** Physically invalid order events (canceling above resting level depth, `PostOnly` spread crosses, non-positive sizes, absent queue quantiles) are masked to `-inf` from live `Book` state prior to Gumbel-Max sampling.
4. **INV-04 (Coupled 3-Arm Common Random Numbers & Wire Latency):** Every counterfactual evaluation steps `Free`, `Visible`, and `Blind` order books using shared `SplitMix64` uniform draws and an explicit wire-to-matching-engine latency ring (`ts_in_delta`).
5. **INV-05 (Strict Trailing Causal Normalization):** Per-instrument daily normalizers (`ADV`, volatility `sigma_d`, median trade size `v_med`, intraday seasonality) for day `d` are computed strictly from `[d - 20, d - 1]`.
6. **INV-06 (Day-Clustered Bootstrap Inference):** All ICAIF '26 `C1`..`C5` confidence intervals and Sim-to-Truth Execution Policy Regret matrices use antisymmetrized buy/sell pairing and day-clustered block bootstrap across at least 20 held-out trading days.
