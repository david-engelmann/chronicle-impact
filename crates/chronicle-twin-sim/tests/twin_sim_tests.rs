//! Integration tests for `chronicle-twin-sim` covering BookEngine semantics,
//! FIFO modify priority, `INV-03` masking, `INV-04` CRN + wire latency, and
//! bilateral Hawkes sign-reflection symmetry.

use chronicle_core::Side;
use chronicle_mbo_ingest::{ARM_BLIND, ARM_FREE, ARM_VISIBLE};
use chronicle_twin_sim::{
    BookEngine, EngineOrderKind, HawkesSsmParams, HawkesSsmState, TwinRolloutConfig, TwinStepper,
    WireLatencyRing, apply_validity_mask_f32, run_parallel_rollouts,
};

#[test]
fn book_engine_supports_fifo_modify_iceberg_postonly_ioc_fok() {
    let mut book = BookEngine::new_default(1024, 512, 9_800).expect("book init");

    // Rest two bids at 10000: order 1 first, order 2 second.
    book.add_order(1, 1, Side::Bid, EngineOrderKind::Limit, 10_000, 100)
        .expect("add 1");
    book.add_order(2, 2, Side::Bid, EngineOrderKind::Limit, 10_000, 100)
        .expect("add 2");
    assert_eq!(
        book.fifo_order_ids_at(Side::Bid, 10_000).unwrap(),
        vec![1, 2]
    );

    // Modify qty decrease at same price preserves FIFO priority.
    book.modify_order(1, 10_000, 60).expect("decrease 1");
    assert_eq!(
        book.fifo_order_ids_at(Side::Bid, 10_000).unwrap(),
        vec![1, 2]
    );

    // Modify qty increase loses FIFO priority (moves to tail).
    book.modify_order(1, 10_000, 120).expect("increase 1");
    assert_eq!(
        book.fifo_order_ids_at(Side::Bid, 10_000).unwrap(),
        vec![2, 1]
    );

    // Price change moves order to tail of new level.
    book.modify_order(2, 10_001, 100).expect("reprice 2");
    assert_eq!(book.fifo_order_ids_at(Side::Bid, 10_001).unwrap(), vec![2]);

    // PostOnly crossing best bid (10001) must reject atomically.
    assert!(
        book.add_order(3, 3, Side::Ask, EngineOrderKind::PostOnly, 10_001, 50)
            .is_err()
    );

    // Rest an Iceberg ask at 10005 with display=20, total=60.
    book.add_order(
        4,
        4,
        Side::Ask,
        EngineOrderKind::Iceberg { display_qty: 20 },
        10_005,
        60,
    )
    .expect("iceberg add");
    assert_eq!(book.best_ask(), Some((10_005, 20)));

    // FOK requesting more than resting ask liquidity (60 total incl hidden) rejects atomically.
    assert!(
        book.add_order(5, 5, Side::Bid, EngineOrderKind::Fok, 10_005, 90)
            .is_err()
    );
    assert_eq!(book.best_ask(), Some((10_005, 20)));

    // IOC fills partial or full available quantity cleanly.
    let filled = book
        .add_order(6, 6, Side::Bid, EngineOrderKind::Ioc, 10_005, 25)
        .expect("ioc fill");
    assert_eq!(filled, 25);

    // Cancel remaining iceberg.
    book.cancel_order(4).expect("cancel iceberg");
    assert!(book.best_ask().is_none());
}

#[test]
fn inv03_validity_mask_sets_invalid_logits_to_neg_inf() {
    let mut book = BookEngine::new_default(256, 256, 9_900).expect("book init");
    book.add_order(1, 1, Side::Bid, EngineOrderKind::Limit, 10_000, 50)
        .expect("bid");
    let mask = book.validity_mask(9_999, 0);
    assert!(mask.can_cancel_bid);
    assert!(!mask.can_cancel_ask);
    assert!(!mask.can_post_only_ask);
    assert!(!mask.size_positive);

    let mut logits = [1.2f32, 0.5, -0.3, 2.1];
    let valid = [
        mask.can_cancel_bid,
        mask.can_cancel_ask,
        mask.can_post_only_ask,
        mask.size_positive,
    ];
    apply_validity_mask_f32(&mut logits, &valid);
    assert!(logits[0].is_finite());
    assert_eq!(logits[1], f32::NEG_INFINITY);
    assert_eq!(logits[2], f32::NEG_INFINITY);
    assert_eq!(logits[3], f32::NEG_INFINITY);
}

#[test]
fn inv04_wire_latency_ring_delays_until_deadline() {
    let mut ring = WireLatencyRing::new(8, 2_000_000);
    assert!(ring.push(100, 50, 0, 10, 0));
    assert!(ring.push(120, 10, 1, 20, 0));
    assert_eq!(ring.in_flight(), 2);
    assert!(ring.pop_ready(125).is_none());
    let first = ring.pop_ready(130).expect("order arriving at 130");
    assert_eq!(first.qty, 20);
    assert!(ring.pop_ready(149).is_none());
    let second = ring.pop_ready(150).expect("order arriving at 150");
    assert_eq!(second.qty, 10);
    assert_eq!(ring.in_flight(), 0);
}

#[test]
fn inv04_coupled_3arm_crn_determinism_and_parallel_parity() {
    let cfg = TwinRolloutConfig::default();
    let mut s1 = TwinStepper::new(cfg).expect("s1");
    let mut s2 = TwinStepper::new(cfg).expect("s2");
    let r1 = s1.run(60).expect("r1");
    let r2 = s2.run(60).expect("r2");
    assert_eq!(r1, r2);
    assert_eq!(r1.len(), 180);
    assert_eq!(r1[0].arm_id, ARM_FREE);
    assert_eq!(r1[1].arm_id, ARM_VISIBLE);
    assert_eq!(r1[2].arm_id, ARM_BLIND);

    // Parallel rollout matches sequential seed run bit-for-bit.
    let par = run_parallel_rollouts(cfg, &[cfg.seed, cfg.seed + 1], 60).expect("parallel");
    assert_eq!(par[0], r1);
}

#[test]
fn hawkes_state_is_bilaterally_reflection_symmetric() {
    let params = HawkesSsmParams::default();
    let mut pos = HawkesSsmState::new(100.0);
    let mut neg = HawkesSsmState::new(-100.0);

    pos.step_impulse(1.5, 0.2);
    neg.step_impulse(0.2, 1.5);
    pos.apply_trade_anchor(1.0, 25.0, &params);
    neg.apply_trade_anchor(-1.0, 25.0, &params);

    let p_plus = pos.limit_bid_prob(101.0, &params);
    let p_minus = neg.limit_bid_prob(-101.0, &params);
    assert!((p_plus + p_minus - 1.0).abs() < 1e-12);
    // Mid above anchor (D > 0) suppresses same-side buying and boosts opposite-side ask replenishment.
    assert!(pos.limit_bid_prob(102.0, &params) < 0.5);
    assert!(pos.market_buy_prob(102.0, &params) < 0.5);
}
