//! Coupled 3-arm Common Random Numbers (`Free`, `Visible`, `Blind`) stepper
//! with zero steady-state heap allocations per stepped event (`INV-01`, `INV-04`).

use chronicle_core::Side;
use chronicle_mbo_ingest::{
    ARM_BLIND, ARM_FREE, ARM_VISIBLE, DEPTH_LEVELS, SplitMix64, TwinStepRecord,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::book_engine::{BookEngine, EngineError, EngineOrderKind, apply_validity_mask_f32};
use crate::hawkes_ssm::{HawkesSsmParams, HawkesSsmState};
use crate::latency_ring::WireLatencyRing;

/// Configuration for a coupled 3-arm twin rollout.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TwinRolloutConfig {
    /// Deterministic 64-bit seed driving shared `SplitMix64` draws (`INV-04`).
    pub seed: u64,
    /// Starting timestamp in nanoseconds since UNIX epoch.
    pub start_ts_ns: i64,
    /// Inter-event step interval in nanoseconds.
    pub step_ns: i64,
    /// Wire-to-matching-engine latency (`ts_in_delta`) in nanoseconds.
    pub wire_latency_ns: i64,
    /// Base tick value in the book grid (e.g., `10_000` for `$100.00` in cents).
    pub anchor_tick: u64,
    /// Number of ticks per side in the fixed grid.
    pub grid_len: u32,
    /// Fixed quote units per tick scaled to `1e9` when emitting Arrow rows.
    pub tick_scale_1e9: i64,
    /// Max live orders per book arm arena.
    pub max_orders: u32,
    /// Child order side (`0=Buy`, `1=Sell`).
    pub child_side: u8,
    /// Child order slice quantity per scheduled step.
    pub child_slice_qty: u64,
    /// First step at which child orders are submitted.
    pub child_start_step: usize,
    /// Exclusive end step for child order submissions.
    pub child_end_step: usize,
}

impl Default for TwinRolloutConfig {
    fn default() -> Self {
        Self {
            seed: 20_261_222,
            start_ts_ns: 1_766_413_800_000_000_000,
            step_ns: 1_000_000,
            wire_latency_ns: 2_500_000,
            anchor_tick: 10_000,
            grid_len: 1024,
            tick_scale_1e9: 10_000_000, // $0.01 per tick
            max_orders: 4096,
            child_side: 0,
            child_slice_qty: 40,
            child_start_step: 15,
            child_end_step: 65,
        }
    }
}

/// Coupled 3-arm simulator owning all three order books, Hawkes states,
/// shared PRNG, and wire-latency ring in pre-allocated storage.
pub struct TwinStepper {
    free_book: BookEngine,
    vis_book: BookEngine,
    blind_book: BookEngine,
    free_ssm: HawkesSsmState,
    vis_ssm: HawkesSsmState,
    blind_ssm: HawkesSsmState,
    params: HawkesSsmParams,
    rng: SplitMix64,
    latency_ring: WireLatencyRing,
    config: TwinRolloutConfig,
    next_order_id: u64,
    step_idx: usize,
    grid_start_tick: u64,
}

impl TwinStepper {
    /// Allocate and seed all three coupled order books identically.
    ///
    /// # Errors
    /// Returns [`EngineError`] if book initialization or initial depth seeding fails.
    pub fn new(config: TwinRolloutConfig) -> Result<Self, EngineError> {
        let half = u64::from(config.grid_len / 2);
        let grid_start_tick = config.anchor_tick.saturating_sub(half).max(1);
        let mut free_book =
            BookEngine::new_default(config.max_orders, config.grid_len, grid_start_tick)?;
        let mut vis_book =
            BookEngine::new_default(config.max_orders, config.grid_len, grid_start_tick)?;
        let mut blind_book =
            BookEngine::new_default(config.max_orders, config.grid_len, grid_start_tick)?;

        let mut next_order_id = 1u64;
        // Seed symmetric L1..L10 resting depth identically across all 3 arms.
        for offset in 1..=DEPTH_LEVELS as u64 {
            let bid_px = config.anchor_tick - offset;
            let ask_px = config.anchor_tick + offset;
            let qty = 300 + offset * 40;
            free_book.add_order(
                next_order_id,
                1,
                Side::Bid,
                EngineOrderKind::Limit,
                bid_px,
                qty,
            )?;
            vis_book.add_order(
                next_order_id,
                1,
                Side::Bid,
                EngineOrderKind::Limit,
                bid_px,
                qty,
            )?;
            blind_book.add_order(
                next_order_id,
                1,
                Side::Bid,
                EngineOrderKind::Limit,
                bid_px,
                qty,
            )?;
            next_order_id += 1;

            free_book.add_order(
                next_order_id,
                1,
                Side::Ask,
                EngineOrderKind::Limit,
                ask_px,
                qty,
            )?;
            vis_book.add_order(
                next_order_id,
                1,
                Side::Ask,
                EngineOrderKind::Limit,
                ask_px,
                qty,
            )?;
            blind_book.add_order(
                next_order_id,
                1,
                Side::Ask,
                EngineOrderKind::Limit,
                ask_px,
                qty,
            )?;
            next_order_id += 1;
        }

        let anchor_f = config.anchor_tick as f64;
        let params = HawkesSsmParams::default();
        Ok(Self {
            free_book,
            vis_book,
            blind_book,
            free_ssm: HawkesSsmState::new(anchor_f),
            vis_ssm: HawkesSsmState::new(anchor_f),
            blind_ssm: HawkesSsmState::new(anchor_f),
            params,
            rng: SplitMix64::new(config.seed),
            latency_ring: WireLatencyRing::new(64, config.wire_latency_ns),
            config,
            next_order_id,
            step_idx: 0,
            grid_start_tick,
        })
    }

    /// Current discrete step index.
    #[must_use]
    pub const fn step_idx(&self) -> usize {
        self.step_idx
    }

    /// Step all 3 coupled arms (`Free`, `Visible`, `Blind`) once, writing 3 rows
    /// into caller-owned `out_records` with ZERO heap allocations (`INV-01`, `INV-04`).
    ///
    /// # Errors
    /// Returns [`EngineError::InvalidParams`] if `out_records.len() < 3`.
    pub fn step_once(&mut self, out_records: &mut [TwinStepRecord]) -> Result<(), EngineError> {
        if out_records.len() < 3 {
            return Err(EngineError::InvalidParams(
                "out_records must hold at least 3 rows",
            ));
        }

        let ts_ns = self
            .config
            .start_ts_ns
            .saturating_add((self.step_idx as i64).saturating_mul(self.config.step_ns));

        // 1. Schedule child metaorder slice into the wire-latency ring (`ts_in_delta`).
        if self.step_idx >= self.config.child_start_step
            && self.step_idx < self.config.child_end_step
            && self.config.child_slice_qty > 0
            && self.step_idx.is_multiple_of(2)
        {
            let _ = self.latency_ring.push(
                ts_ns,
                self.config.wire_latency_ns,
                self.config.child_side,
                self.config.child_slice_qty,
                0,
            );
        }

        // 2. Shared Common Random Numbers drawn ONCE per step for all 3 arms (`INV-04`).
        let gumbel_add = self.rng.next_gumbel() as f32;
        let gumbel_mkt = self.rng.next_gumbel() as f32;
        let u_size = self.rng.next_u64();
        let u_offset = self.rng.next_bounded_u64(4) + 1;
        let base_qty = 40 + (u_size % 80);

        let child_order = self.latency_ring.pop_ready(ts_ns);
        let mut vis_child_fill = 0i64;
        let mut blind_child_fill = 0i64;

        // 3. Deliver arriving child order to Visible & Blind arms ONLY.
        if let Some(ord) = child_order {
            let side = if ord.side == 0 { Side::Bid } else { Side::Ask };
            let sign = if ord.side == 0 { 1.0 } else { -1.0 };

            let vis_px = self.aggressive_price(&self.vis_book, side);
            let vis_oid = self.alloc_oid();
            if let Ok(filled) =
                self.vis_book
                    .add_order(vis_oid, 99, side, EngineOrderKind::Ioc, vis_px, ord.qty)
            {
                vis_child_fill = filled as i64;
                if filled > 0 {
                    if ord.side == 0 {
                        self.vis_ssm.step_impulse(0.0, 1.0);
                    } else {
                        self.vis_ssm.step_impulse(1.0, 0.0);
                    }
                    self.vis_ssm
                        .apply_trade_anchor(sign, filled as f64, &self.params);
                }
            }

            let blind_px = self.aggressive_price(&self.blind_book, side);
            let blind_oid = self.alloc_oid();
            if let Ok(filled) = self.blind_book.add_order(
                blind_oid,
                99,
                side,
                EngineOrderKind::Ioc,
                blind_px,
                ord.qty,
            ) {
                blind_child_fill = filled as i64;
                // Blind arm intentionally omits behavioral Hawkes feedback (control arm).
            }
        }

        // 4. Shared endogenous reaction step across Free, Visible, and Blind.
        // Blind uses Free's SSM state so it isolates pure book-clearing mechanics (C3).
        let free_oid = self.alloc_oid();
        let vis_oid = self.alloc_oid();
        let blind_oid = self.alloc_oid();
        let mkt_oid_base = self.alloc_oid();
        let _ = self.alloc_oid();
        let _ = self.alloc_oid();

        let free_mid = self
            .free_book
            .mid_price()
            .unwrap_or(self.config.anchor_tick as f64);
        let vis_mid = self
            .vis_book
            .mid_price()
            .unwrap_or(self.config.anchor_tick as f64);
        let blind_mid = self
            .blind_book
            .mid_price()
            .unwrap_or(self.config.anchor_tick as f64);

        // Passive replenishment (validity-masked PostOnly per INV-03).
        let free_p_bid = self.free_ssm.limit_bid_prob(free_mid, &self.params) as f32;
        let vis_p_bid = self.vis_ssm.limit_bid_prob(vis_mid, &self.params) as f32;

        Self::submit_masked_post_only(
            &mut self.free_book,
            free_oid,
            free_p_bid,
            gumbel_add,
            u_offset,
            base_qty,
        );
        Self::submit_masked_post_only(
            &mut self.vis_book,
            vis_oid,
            vis_p_bid,
            gumbel_add,
            u_offset,
            base_qty,
        );
        // Blind receives the exact same replenishment decision as Free (no feedback!).
        Self::submit_masked_post_only(
            &mut self.blind_book,
            blind_oid,
            free_p_bid,
            gumbel_add,
            u_offset,
            base_qty,
        );

        // Aggressive IOC liquidity consumption every 3rd step.
        if self.step_idx.is_multiple_of(3) {
            let free_buy_p = self.free_ssm.market_buy_prob(free_mid, &self.params) as f32;
            let vis_buy_p = self.vis_ssm.market_buy_prob(vis_mid, &self.params) as f32;
            let trade_qty = 20 + (u_size % 35);

            let free_side = Self::choose_side(free_buy_p, gumbel_mkt);
            let vis_side = Self::choose_side(vis_buy_p, gumbel_mkt);

            let f_px = self.aggressive_price(&self.free_book, free_side);
            let v_px = self.aggressive_price(&self.vis_book, vis_side);
            let b_px = self.aggressive_price(&self.blind_book, free_side);

            if let Ok(filled) = self.free_book.add_order(
                mkt_oid_base,
                2,
                free_side,
                EngineOrderKind::Ioc,
                f_px,
                trade_qty,
            ) && filled > 0
            {
                let sign = if free_side == Side::Bid { 1.0 } else { -1.0 };
                self.free_ssm
                    .apply_trade_anchor(sign, filled as f64, &self.params);
                self.free_ssm.step_impulse(
                    if free_side == Side::Bid { 0.4 } else { 0.0 },
                    if free_side == Side::Ask { 0.4 } else { 0.0 },
                );
            }
            if let Ok(filled) = self.vis_book.add_order(
                mkt_oid_base + 1,
                2,
                vis_side,
                EngineOrderKind::Ioc,
                v_px,
                trade_qty,
            ) && filled > 0
            {
                let sign = if vis_side == Side::Bid { 1.0 } else { -1.0 };
                self.vis_ssm
                    .apply_trade_anchor(sign, filled as f64, &self.params);
                self.vis_ssm.step_impulse(
                    if vis_side == Side::Bid { 0.4 } else { 0.0 },
                    if vis_side == Side::Ask { 0.4 } else { 0.0 },
                );
            }
            let _ = self.blind_book.add_order(
                mkt_oid_base + 2,
                2,
                free_side,
                EngineOrderKind::Ioc,
                b_px,
                trade_qty,
            );
            let _ = blind_mid;
            self.blind_ssm.step_impulse(
                if free_side == Side::Bid { 0.4 } else { 0.0 },
                if free_side == Side::Ask { 0.4 } else { 0.0 },
            );
        } else {
            self.free_ssm.step_impulse(0.0, 0.0);
            self.vis_ssm.step_impulse(0.0, 0.0);
            self.blind_ssm.step_impulse(0.0, 0.0);
        }

        // 5. Ensure top-of-book never permanently drains during long rollouts (zero-alloc).
        self.replenish_floor_if_thin();

        // 6. Snapshot all 3 arms directly into caller-owned output slice.
        out_records[0] = self.capture_record(ts_ns, ARM_FREE, 0);
        out_records[1] = self.capture_record(ts_ns, ARM_VISIBLE, vis_child_fill);
        out_records[2] = self.capture_record(ts_ns, ARM_BLIND, blind_child_fill);
        self.step_idx += 1;
        Ok(())
    }

    /// Run `n_steps` into a caller-allocated buffer of length `>= n_steps * 3`.
    ///
    /// # Errors
    /// Returns [`EngineError`] if buffer is undersized or a book op rejects unexpectedly.
    pub fn run_into(
        &mut self,
        n_steps: usize,
        out_records: &mut [TwinStepRecord],
    ) -> Result<(), EngineError> {
        if out_records.len() < n_steps * 3 {
            return Err(EngineError::InvalidParams(
                "out_records too small for n_steps * 3",
            ));
        }
        for i in 0..n_steps {
            let start = i * 3;
            self.step_once(&mut out_records[start..start + 3])?;
        }
        Ok(())
    }

    /// Convenience helper allocating the output buffer once and returning `n_steps * 3` rows.
    ///
    /// # Errors
    /// Returns [`EngineError`] on failure.
    pub fn run(&mut self, n_steps: usize) -> Result<Vec<TwinStepRecord>, EngineError> {
        let empty = TwinStepRecord {
            ts_event_ns: 0,
            arm_id: ARM_FREE,
            mid_px_1e9: 0,
            efficient_px_1e9: 0,
            bid_depth_l1_l10: [0; DEPTH_LEVELS],
            ask_depth_l1_l10: [0; DEPTH_LEVELS],
            child_fill_qty: 0,
        };
        let mut out = vec![empty; n_steps * 3];
        self.run_into(n_steps, &mut out)?;
        Ok(out)
    }

    fn alloc_oid(&mut self) -> u64 {
        let id = self.next_order_id;
        self.next_order_id = self.next_order_id.wrapping_add(1).max(1);
        id
    }

    fn aggressive_price(&self, book: &BookEngine, side: Side) -> u64 {
        match side {
            Side::Bid => book
                .best_ask()
                .map_or(self.config.anchor_tick + 2, |(p, _)| {
                    book.clamp_price(p + 1)
                }),
            Side::Ask => book
                .best_bid()
                .map_or(self.config.anchor_tick.saturating_sub(2), |(p, _)| {
                    book.clamp_price(p.saturating_sub(1))
                }),
        }
    }

    fn choose_side(prob_bid: f32, gumbel: f32) -> Side {
        let p = prob_bid.clamp(1e-5, 1.0 - 1e-5);
        let logit = (p / (1.0 - p)).ln();
        if logit + gumbel >= 0.0 {
            Side::Bid
        } else {
            Side::Ask
        }
    }

    fn submit_masked_post_only(
        book: &mut BookEngine,
        oid: u64,
        prob_bid: f32,
        gumbel: f32,
        offset_ticks: u64,
        qty: u64,
    ) {
        let mid_u = book
            .mid_price()
            .map_or(book.grid_start_tick() + 10, |m| m.round() as u64);
        let bid_px = book.clamp_price(mid_u.saturating_sub(offset_ticks));
        let ask_px = book.clamp_price(mid_u.saturating_add(offset_ticks));

        let mask_b = book.validity_mask(bid_px, qty);
        let mask_a = book.validity_mask(ask_px, qty);
        let p = prob_bid.clamp(1e-5, 1.0 - 1e-5);
        let logit_b = (p / (1.0 - p)).ln();
        let mut logits = [logit_b + gumbel, -logit_b];
        let valid = [
            mask_b.can_post_only_bid && mask_b.size_positive,
            mask_a.can_post_only_ask && mask_a.size_positive,
        ];
        apply_validity_mask_f32(&mut logits, &valid);

        if logits[0].is_finite() && logits[0] >= logits[1] {
            let _ = book.add_order(oid, 10, Side::Bid, EngineOrderKind::PostOnly, bid_px, qty);
        } else if logits[1].is_finite() {
            let _ = book.add_order(oid, 10, Side::Ask, EngineOrderKind::PostOnly, ask_px, qty);
        }
    }

    fn replenish_floor_if_thin(&mut self) {
        let anchor = self.config.anchor_tick;
        let oid_a = self.alloc_oid();
        let oid_b = self.alloc_oid();
        let oid_c = self.alloc_oid();
        let oid_d = self.alloc_oid();
        let oid_e = self.alloc_oid();
        let oid_f = self.alloc_oid();
        let fallback_start = self.grid_start_tick + 2;
        Self::ensure_two_sided(
            &mut self.free_book,
            anchor.max(fallback_start),
            oid_a,
            oid_b,
        );
        Self::ensure_two_sided(&mut self.vis_book, anchor.max(fallback_start), oid_c, oid_d);
        Self::ensure_two_sided(
            &mut self.blind_book,
            anchor.max(fallback_start),
            oid_e,
            oid_f,
        );
    }

    fn ensure_two_sided(book: &mut BookEngine, anchor: u64, oid_bid: u64, oid_ask: u64) {
        if book.best_bid().is_none() {
            let px = book
                .best_ask()
                .map_or(anchor.saturating_sub(1), |(a, _)| a.saturating_sub(2));
            let _ = book.add_order(
                oid_bid,
                1,
                Side::Bid,
                EngineOrderKind::PostOnly,
                book.clamp_price(px),
                300,
            );
        }
        if book.best_ask().is_none() {
            let px = book
                .best_bid()
                .map_or(anchor.saturating_add(1), |(b, _)| b.saturating_add(2));
            let _ = book.add_order(
                oid_ask,
                1,
                Side::Ask,
                EngineOrderKind::PostOnly,
                book.clamp_price(px),
                300,
            );
        }
    }

    fn capture_record(
        &mut self,
        ts_event_ns: i64,
        arm_id: u8,
        child_fill_qty: i64,
    ) -> TwinStepRecord {
        let mut bid_depth_l1_l10 = [0i64; DEPTH_LEVELS];
        let mut ask_depth_l1_l10 = [0i64; DEPTH_LEVELS];
        let (mid_tick, eff_tick) = match arm_id {
            ARM_FREE => {
                self.free_book
                    .snapshot_depths(&mut bid_depth_l1_l10, &mut ask_depth_l1_l10);
                (
                    self.free_book
                        .mid_price()
                        .unwrap_or(self.config.anchor_tick as f64),
                    self.free_ssm.efficient_tick,
                )
            }
            ARM_VISIBLE => {
                self.vis_book
                    .snapshot_depths(&mut bid_depth_l1_l10, &mut ask_depth_l1_l10);
                (
                    self.vis_book
                        .mid_price()
                        .unwrap_or(self.config.anchor_tick as f64),
                    self.vis_ssm.efficient_tick,
                )
            }
            _ => {
                self.blind_book
                    .snapshot_depths(&mut bid_depth_l1_l10, &mut ask_depth_l1_l10);
                (
                    self.blind_book
                        .mid_price()
                        .unwrap_or(self.config.anchor_tick as f64),
                    self.blind_ssm.efficient_tick,
                )
            }
        };
        TwinStepRecord {
            ts_event_ns,
            arm_id,
            mid_px_1e9: (mid_tick * (self.config.tick_scale_1e9 as f64)).round() as i64,
            efficient_px_1e9: (eff_tick * (self.config.tick_scale_1e9 as f64)).round() as i64,
            bid_depth_l1_l10,
            ask_depth_l1_l10,
            child_fill_qty,
        }
    }
}

/// Run multiple independent rollout seeds in parallel via `rayon`.
///
/// # Errors
/// Returns the first [`EngineError`] encountered across worker threads.
pub fn run_parallel_rollouts(
    base_config: TwinRolloutConfig,
    seeds: &[u64],
    n_steps: usize,
) -> Result<Vec<Vec<TwinStepRecord>>, EngineError> {
    seeds
        .par_iter()
        .map(|&seed| {
            let mut cfg = base_config;
            cfg.seed = seed;
            let mut stepper = TwinStepper::new(cfg)?;
            stepper.run(n_steps)
        })
        .collect()
}
