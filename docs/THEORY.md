# Mathematical Theory — `chronicle-impact`

This document specifies the mathematical structure of the bilateral sign-reflection equivariant `QR-Hawkes-SSM`, the coupled 3-arm counterfactual benchmark derived from *LOB-Impact Benchmark: Emergent Market Impact in Generative Limit Order Book Models* (Nigmatulin et al., ICAIF 2026, `arXiv:2610.27100`), the Sim-to-Truth Execution Policy Regret Matrix, and the competing-risks adverse-selection survival estimator.

## 1. Bilateral Sign-Reflection Equivariance (`INV-02`, Claim `C1`)

Standard unconstrained neural L3 LOB generators trained for next-event likelihood accumulate tiny asymmetric biases between bid and ask logits, compounding into macroscopic free-generation midprice drift (failing `C1`).

Define the bilateral reflection operator `R` acting on history `H_t = (B_t, A_t, S_t, D_t, u_t^B, u_t^A)` and next event `e_t = (Delta t, a, s, k, v, q)`:
- Bid/ask feature streams swap: `R(B_t, A_t) = (A_t, B_t)`
- Hawkes propagator banks swap: `R(u_t^B, u_t^A) = (u_t^A, u_t^B)`
- Signed dislocation flips sign: `R(D_t) = -D_t`
- Event side flips sign: `R(s) = -s` (with `s = +1` Bid, `s = -1` Ask), while `(Delta t, a, k, v, q)` remain invariant.

`QRHawkesSSM` processes both oriented views through **identical shared weights** and a zero-initial-state fixed-tree diagonal selective SSM:
$$h_t^+ = f_\theta(B_t, A_t, S_t, u_t^B, u_t^A, +D_t), \qquad h_t^- = f_\theta(A_t, B_t, S_t, u_t^A, u_t^B, -D_t).$$

Under `R`, the two inputs swap bit-for-bit, so `h_t^+ <-> h_t^-` identically. Forming:
$$h_t^{\mathrm{sym}} = \frac{1}{2}(h_t^+ + h_t^-), \qquad h_t^{\mathrm{anti}} = \frac{1}{2}(h_t^+ - h_t^-)$$
yields exact invariance `h_t^{\mathrm{sym}}(R(H_t)) = h_t^{\mathrm{sym}}(H_t)` and exact antisymmetry `h_t^{\mathrm{anti}}(R(H_t)) = -h_t^{\mathrm{anti}}(H_t)`.

- Symmetric heads (`Delta t`, `action`, `abs_tick`, `size_bin`, `queue_bin`) consume strictly `h_t^{\mathrm{sym}}`.
- The signed side head uses a **strictly zero-bias** linear map `z_t^0 = w^\top h_t^{\mathrm{anti}}`.

Therefore, for every history and event:
$$\left|\log P_\theta(R(e_t) \mid R(H_t)) - \log P_\theta(e_t \mid H_t)\right| = 0 \quad (\text{exact up to fp32 rounding, verified } < 10^{-5}).$$

## 2. 12-Mode Hawkes Propagator Bank & Efficient-Price Anchor

To resolve both the Square-Root Law overshoot (`C4`, where short-context SSMs produce `delta > 0.75`) and missing post-trade decay (`C5`, matching real-market retention of roughly `2/3` of peak impact at `t = 2T`), `QR-Hawkes-SSM` tracks:

1. **Log-spaced exponential Hawkes bank (`K = 12`):** For modes `k = 0, ..., 11`, decay rates `beta_k = 2^{-k}` define discrete retention factors `gamma_k = exp(-beta_k)`, spanning single-event transients to `~2048`-event memory:
   $$u_{t,k}^B = \gamma_k u_{t-1,k}^B + \iota_t^B, \qquad u_{t,k}^A = \gamma_k u_{t-1,k}^A + \iota_t^A.$$
   Each mode is computed via the fixed binary-tree Hillis-Steele affine monoid scan `(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)` so evaluation order is independent of batch size `B`.
2. **Latent efficient-price anchor `S_tilde_t`:** Inspired by the Bouchaud–Gefen–Potters–Wyart (2004) propagator picture where market order persistence is offset by mean-reverting limit replenishment, permanent adverse-selection drift moves `S_tilde_t` causally:
   $$\tilde{S}_t = \tilde{S}_{t-1} + \eta \, s_{t-1} \sqrt{v_{t-1}}.$$
3. **Dislocation restoring force:** Defining signed dislocation `D_t = (P_mid_t - S_tilde_t) / tick_size` and effective dislocation `D_t^{\mathrm{eff}} = D_t + \kappa \sum_{k=0}^{11} w_k (u_{t,k}^B - u_{t,k}^A)` (with `w_k = softplus(raw_w_k) >= 0`), action-conditional side logits shift as:
   - `LimitAdd`: `z_t = z_t^0 - alpha_rep * D_t^{\mathrm{eff}}` (when `D_t > 0`, opposite-side **ask** replenishment rises relative to bid)
   - `MarketTrade`: `z_t = z_t^0 - alpha_adv * D_t^{\mathrm{eff}}` (when `D_t > 0`, same-side aggressive **buy** consumption falls)
   - `Cancel`: `z_t = z_t^0 + alpha_cxl * D_t^{\mathrm{eff}}`

Because `R` maps `(s, D_t^{\mathrm{eff}}) -> (-s, -D_t^{\mathrm{eff}})`, the product `s * D_t^{\mathrm{eff}}` is strictly invariant, preserving `INV-02`.

## 3. Coupled 3-Arm Counterfactuals & ICAIF '26 `C1..C5` Ladder

For each held-out day `d` normalized strictly from `[d - 20, d - 1]` (`INV-05`), we step three order books simultaneously using shared `SplitMix64` Gumbel-Max uniforms and an explicit wire-to-matching-engine latency ring (`ts_in_delta`, `INV-04`):
- **Free arm (`arm_id = 0`):** Unperturbed endogenous market.
- **Visible arm (`arm_id = 1`):** Receives the metaorder slices and feeds resulting state changes back through `QR-Hawkes-SSM`.
- **Blind arm (`arm_id = 2`):** Receives the identical metaorder slices but keeps the Free arm's reaction state, isolating pure mechanical book-clearing effects (`C3`).

For every participation rate `f = Q / (T * ADV)`, buy (`+1`) and sell (`-1`) metaorders are antisymmetrized (`I = 0.5 * (I_buy - I_sell) / sigma_d`) and aggregated via day-clustered block bootstrap across `D >= 20` held-out days (`INV-06`). Criteria:
- **C1 (Flow Balance & Zero Drift):** `|gamma_flow_diff| <= 0.10`, `|H_diff| <= 0.02`, `|drift| <= 5.0` ticks.
- **C2 (Impact Exists & Concavity):** Unique interior minimum of power-law SSE in `delta` with `R^2 >= 0.85`.
- **C3 (Beyond Book Mechanics):** `mean(Visible / Blind) >= 3.0`.
- **C4 (Square-Root Law):** 95% bootstrap CI of `delta` overlaps `[0.45, 0.55]` and `Y in [0.30, 1.15]`.
- **C5 (Post-Trade Relaxation):** Phase 3 retention ratio `I(2T) / I(T) in [0.50, 0.78]`.

## 4. The Sim-to-Truth Execution Policy Regret Matrix

Let `pi(M)` denote the child-order schedule `w = (w_0, ..., w_{N-1})` (`sum_i w_i = 1`) chosen by an execution family (`TWAP`, Almgren–Chriss 2001, Obizhaeva–Wang 2013, or Adaptive Queue-Reactive) when calibrated inside simulator physics `M`. Evaluated on a held-out coupled world `W`, expected risk-adjusted Implementation Shortfall (bps) decomposes into transient/permanent propagator impact, temporary slippage, and inventory variance:
$$\mathrm{IS}(w; W) = \sum_{i=0}^{N-1} w_i \left[\sigma_d Y_W \left(\sum_{j \le i} q_j G_W\!\left(\frac{i-j}{N}\right)\right)^{\delta_W} + 2.5\,\gamma_W \sigma_d (N q_i)\right] + \lambda \sigma_d^2 \frac{1}{N}\sum_{i=0}^{N-1} R_i^2,$$
where `q_i = w_i * f` and `R_i = 1 - sum_{j<=i} w_j`. The Sim-to-Truth regret is:
$$\mathrm{Regret}(M, \pi \to W) = \mathrm{IS}(\pi(M); W) - \min_{\pi'} \mathrm{IS}(\pi'(W); W).$$

Two qualitative failure modes emerge under misspecification:
- **Static Replay (`delta = 0`, no impact):** Policies believe execution is costless and front-load aggressively (`TWAP`-violating decay), incurring severe temporary and concave peak slippage on `QR-Hawkes-SSM`.
- **Short-Context SSM (`delta > 0.75`, weak relaxation):** Policies overestimate permanent cost and underestimate queue healing, over-smoothing execution and failing to harvest transient replenishment (paying unnecessary risk-aversion and slippage penalties relative to Obizhaeva–Wang / Adaptive QR on `QR-Hawkes-SSM`).

## 5. Latency-Conditioned Competing-Risks Adverse Selection

A passive resting limit order faces three mutually exclusive terminal events: `k = 1` (favorable mean-reverting fill), `k = 2` (toxic informed sweep), and `k = 3` (cancel/expiry), plus right-censoring at horizon `H`. Naive Kaplan-Meier treats competing events as independent censoring and overstates fill probability. `toxicity_hazard.py` uses the exact **Aalen-Johansen Cumulative Incidence Function (CIF)**:
$$\hat{S}(t) = \prod_{t_j \le t}\left(1 - \frac{d(t_j)}{n(t_j)}\right), \qquad \hat{F}_k(t) = \sum_{t_j \le t} \hat{S}(t_j^-) \frac{d_k(t_j)}{n(t_j)},$$
satisfying exact probability mass conservation `\hat{S}(t) + \sum_{k=1}^3 \hat{F}_k(t) = 1` at every grid point. Conditioning the cause-specific hazards on wire-to-matching-engine latency `delta_lat_ns` (`ts_in_delta`) captures why higher latency simultaneously raises informed pick-off hazard and suppresses defensive cancel hazard.

## Verified References
1. George Nigmatulin, Valentin Mohl, Sascha Frey, Kang Li, Aramis Marti-Shahandeh, Mihai Cucuringu, Anisoara Calinescu, Jakob Foerster, and Stefan Zohren. *LOB-Impact Benchmark: Emergent Market Impact in Generative Limit Order Book Models.* ICAIF 2026 (`arXiv:2610.27100`).
2. Jean-Philippe Bouchaud, Yuval Gefen, Marc Potters, and Matthieu Wyart. *Fluctuations and response in financial markets: the subtle nature of 'random' price changes.* Quantitative Finance, 2004.
3. Robert Almgren and Neil Chriss. *Optimal Execution of Portfolio Transactions.* Journal of Risk, 3(2):5–40, 2001. DOI: `10.21314/JOR.2001.041`.
4. Anna A. Obizhaeva and Jiang Wang. *Optimal Trading Strategy and Supply/Demand Dynamics.* Journal of Financial Markets, 16(1):1–32, 2013.
5. Weibing Huang, Charles-Albert Lehalle, and Mathieu Rosenbaum. *Simulating and analyzing order book data: The queue-reactive model.* Journal of the American Statistical Association, 110(509):107–122, 2015 (`arXiv:1312.0563`).
