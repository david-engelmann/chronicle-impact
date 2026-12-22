//! Release-mode throughput microbenchmark for the coupled 3-arm `TwinStepper`.
//!
//! Measures wall-clock throughput on CPU with pre-allocated buffers (zero
//! steady-state heap allocation verified separately in `tests/zero_alloc.rs`).

#![forbid(unsafe_code)]

use std::time::Instant;

use chronicle_mbo_ingest::{ARM_FREE, DEPTH_LEVELS, TwinStepRecord};
use chronicle_twin_sim::{TwinRolloutConfig, TwinStepper};

fn main() {
    let warmup_steps = 100usize;
    let timed_steps = 5_000usize;

    let cfg = TwinRolloutConfig {
        max_orders: 16_384,
        grid_len: 1024,
        child_start_step: 10,
        child_end_step: 4_000,
        ..Default::default()
    };

    let mut stepper = TwinStepper::new(cfg).expect("stepper initialization succeeds");
    let empty = TwinStepRecord {
        ts_event_ns: 0,
        arm_id: ARM_FREE,
        mid_px_1e9: 0,
        efficient_px_1e9: 0,
        bid_depth_l1_l10: [0; DEPTH_LEVELS],
        ask_depth_l1_l10: [0; DEPTH_LEVELS],
        child_fill_qty: 0,
    };
    let mut scratch = [empty; 3];

    for _ in 0..warmup_steps {
        stepper.step_once(&mut scratch).expect("warmup step");
    }

    let start = Instant::now();
    for _ in 0..timed_steps {
        stepper.step_once(&mut scratch).expect("timed step");
    }
    let elapsed = start.elapsed();

    let arm_events = (timed_steps * 3) as f64;
    let secs = elapsed.as_secs_f64();
    let elapsed_ms = secs * 1_000.0;
    let coupled_steps_per_sec = (timed_steps as f64) / secs;
    let arm_events_per_sec = arm_events / secs;
    let ns_per_arm_event = elapsed.as_nanos() as f64 / arm_events;

    println!("bench_twin_stepper (CPU, release, zero steady-state alloc)");
    println!("  coupled_steps      : {timed_steps}");
    println!("  arm_events         : {}", timed_steps * 3);
    println!("  elapsed_ms         : {elapsed_ms:.3}");
    println!("  coupled_steps_sec  : {coupled_steps_per_sec:.0}");
    println!("  arm_events_sec     : {arm_events_per_sec:.0}");
    println!("  ns_per_arm_event   : {ns_per_arm_event:.1}");
    println!(
        "  last_vis_mid_1e9   : {} (checksum)",
        scratch[1].mid_px_1e9
    );
}
