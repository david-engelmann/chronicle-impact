//! Deterministic offline MBO and daily-statistics generators (`$0` gate).

use crate::mbo::{MboAction, MboEvent, MboSide, PRICE_SCALE_1E9};
use crate::normalizer::DailyMarketStats;
use crate::rng::SplitMix64;

/// Generate deterministic multi-day microstructure stats for causal tests.
#[must_use]
pub fn generate_synthetic_day_history(
    total_days: usize,
    n_buckets: usize,
    seed: u64,
) -> Vec<DailyMarketStats> {
    let mut rng = SplitMix64::new(seed);
    let mut days = Vec::with_capacity(total_days);
    for day_idx in 0..total_days {
        let adv = 1_200_000.0 * (0.18 * rng.next_normal()).exp();
        let sigma_d = 0.015 * (0.15 * rng.next_normal()).exp();
        let v_med = 200.0 * (0.12 * rng.next_normal()).exp();
        let mut profile = Vec::with_capacity(n_buckets);
        let mut sum = 0.0;
        for b in 0..n_buckets {
            let x = if n_buckets > 1 {
                2.0 * (b as f64) / ((n_buckets - 1) as f64) - 1.0
            } else {
                0.0
            };
            let u_shape = 0.8 + 0.65 * x * x;
            let val = u_shape * (0.04 * rng.next_normal()).exp();
            sum += val;
            profile.push(val);
        }
        let mean = sum / (n_buckets.max(1) as f64);
        for v in &mut profile {
            *v /= mean;
        }
        days.push(DailyMarketStats {
            day_idx: day_idx as i64,
            adv,
            sigma_d,
            v_med,
            intraday_profile: profile,
        });
    }
    days
}

/// Generate a deterministic sequence of realistic fixed-point MBO events with
/// explicit `ts_in_delta_ns` wire latency values.
#[must_use]
pub fn generate_synthetic_mbo_events(count: usize, seed: u64, start_ts_ns: i64) -> Vec<MboEvent> {
    let mut rng = SplitMix64::new(seed);
    let mut events = Vec::with_capacity(count);
    let mut mid_px = 100 * PRICE_SCALE_1E9;
    let tick = 10_000_000i64; // $0.01
    let mut ts = start_ts_ns;
    let mut next_oid = 1000u64;

    for seq in 0..count {
        let dt_ns = 100_000 + (rng.next_bounded_u64(900_000) as i64);
        ts += dt_ns;
        let ts_in_delta_ns = 12_000 + (rng.next_bounded_u64(48_000) as i32);
        let side = if rng.next_u64() & 1 == 0 {
            MboSide::Bid
        } else {
            MboSide::Ask
        };
        let draw = rng.next_bounded_u64(100);
        let action = if draw < 45 {
            MboAction::Add
        } else if draw < 72 {
            MboAction::Cancel
        } else if draw < 88 {
            MboAction::Modify
        } else {
            MboAction::Trade
        };
        let offset = 1 + (rng.next_bounded_u64(5) as i64);
        let price_1e9 = match side {
            MboSide::Bid => mid_px - offset * tick,
            MboSide::Ask => mid_px + offset * tick,
            MboSide::None => mid_px,
        };
        let size = 100 * (1 + rng.next_bounded_u64(10) as u32);
        if matches!(action, MboAction::Trade) {
            mid_px += match side {
                MboSide::Bid => tick,
                MboSide::Ask => -tick,
                MboSide::None => 0,
            };
        }
        let order_id = if matches!(action, MboAction::Add) {
            let id = next_oid;
            next_oid += 1;
            id
        } else {
            1000 + rng.next_bounded_u64((next_oid - 1000).max(1))
        };

        events.push(MboEvent {
            ts_event_ns: ts,
            ts_recv_ns: ts + i64::from(ts_in_delta_ns),
            ts_in_delta_ns,
            instrument_id: 42,
            sequence: seq as u32 + 1,
            order_id,
            price_1e9,
            size,
            flags: 0x80, // LAST
            action,
            side,
        });
    }
    events
}
