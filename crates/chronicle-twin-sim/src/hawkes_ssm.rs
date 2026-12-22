//! Pure-Rust zero-allocation `K = 12` log-spaced exponential Hawkes propagator
//! bank (`beta_k = 2^-k`) and permanent adverse-selection anchor `S_tilde_t`.

/// Number of log-spaced exponential Hawkes decay modes.
pub const HAWKES_MODES: usize = 12;

/// Hyperparameters for the fast reference `QR-Hawkes-SSM` state update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HawkesSsmParams {
    /// Permanent adverse-selection price anchor update weight.
    pub permanent_eta: f64,
    /// Dislocation modulation weight for opposite-side limit replenishment.
    pub alpha_rep: f64,
    /// Dislocation modulation weight for same-side aggressive consumption.
    pub alpha_adv: f64,
    /// Scaling factor mapping Hawkes bank imbalance into effective dislocation.
    pub propagator_scale: f64,
    /// Per-mode propagator weights (`k = 0..11`).
    pub weights: [f64; HAWKES_MODES],
}

impl Default for HawkesSsmParams {
    fn default() -> Self {
        let mut weights = [0.0; HAWKES_MODES];
        for (k, w) in weights.iter_mut().enumerate() {
            // Mild power-law profile across log-spaced timescales.
            *w = 1.0 / (1.0 + 0.35 * (k as f64));
        }
        Self {
            permanent_eta: 0.18,
            alpha_rep: 0.55,
            alpha_adv: 0.45,
            propagator_scale: 0.08,
            weights,
        }
    }
}

/// Fixed-size zero-allocation recurrent state for one rollout arm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HawkesSsmState {
    /// Bid-side Hawkes propagator bank `u_bid_{t,k}`.
    pub u_bid: [f64; HAWKES_MODES],
    /// Ask-side Hawkes propagator bank `u_ask_{t,k}`.
    pub u_ask: [f64; HAWKES_MODES],
    /// Precomputed per-mode decay factors `exp(-2^-k)`.
    decays: [f64; HAWKES_MODES],
    /// Latent permanent efficient-price anchor `S_tilde_t` (in ticks).
    pub efficient_tick: f64,
}

impl HawkesSsmState {
    /// Initialize a clean zero-state propagator bank anchored at `initial_mid_tick`.
    #[must_use]
    pub fn new(initial_mid_tick: f64) -> Self {
        let mut decays = [0.0; HAWKES_MODES];
        for (k, d) in decays.iter_mut().enumerate() {
            let beta_k = 2.0_f64.powi(-(k as i32));
            *d = (-beta_k).exp();
        }
        Self {
            u_bid: [0.0; HAWKES_MODES],
            u_ask: [0.0; HAWKES_MODES],
            decays,
            efficient_tick: initial_mid_tick,
        }
    }

    /// Update the 12-mode bank with one event impulse (zero heap allocations).
    pub fn step_impulse(&mut self, bid_impulse: f64, ask_impulse: f64) {
        for k in 0..HAWKES_MODES {
            let d = self.decays[k];
            self.u_bid[k] = d * self.u_bid[k] + bid_impulse;
            self.u_ask[k] = d * self.u_ask[k] + ask_impulse;
        }
    }

    /// Update the permanent efficient-price anchor after a signed trade (`+1` buy, `-1` sell).
    pub fn apply_trade_anchor(
        &mut self,
        trade_sign: f64,
        trade_qty: f64,
        params: &HawkesSsmParams,
    ) {
        let qty = trade_qty.max(0.0);
        self.efficient_tick += params.permanent_eta * trade_sign * qty.sqrt();
    }

    /// Compute signed effective dislocation `D_t = (P_mid_t - S_tilde_t) + scale * prop_imb`.
    #[must_use]
    pub fn effective_dislocation(&self, mid_tick: f64, params: &HawkesSsmParams) -> f64 {
        let mut prop_imb = 0.0;
        for k in 0..HAWKES_MODES {
            prop_imb += params.weights[k] * (self.u_bid[k] - self.u_ask[k]);
        }
        (mid_tick - self.efficient_tick) + params.propagator_scale * prop_imb
    }

    /// Compute probability of a buy-side (`+1`) vs sell-side (`-1`) limit addition
    /// given effective dislocation `D_t` (bilateral sign-reflection equivariant).
    #[must_use]
    pub fn limit_bid_prob(&self, mid_tick: f64, params: &HawkesSsmParams) -> f64 {
        let d = self.effective_dislocation(mid_tick, params);
        // When D_t > 0 (price pushed above anchor), opposite-side Ask replenishment rises
        // (so P(Bid limit) drops via -alpha_rep * D_t).
        sigmoid(-params.alpha_rep * d)
    }

    /// Compute probability of a buy-side aggressive trade given effective dislocation `D_t`.
    #[must_use]
    pub fn market_buy_prob(&self, mid_tick: f64, params: &HawkesSsmParams) -> f64 {
        let d = self.effective_dislocation(mid_tick, params);
        sigmoid(-params.alpha_adv * d)
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    let clamped = x.clamp(-20.0, 20.0);
    1.0 / (1.0 + (-clamped).exp())
}
