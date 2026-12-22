//! Zero steady-state heap allocation proof test (`INV-01`).
//!
//! Uses a custom `#[global_allocator]` wrapping `std::alloc::System` to count
//! every allocation performed during coupled 3-arm event stepping.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use chronicle_mbo_ingest::{ARM_FREE, DEPTH_LEVELS, TwinStepRecord};
use chronicle_twin_sim::{TwinRolloutConfig, TwinStepper};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to the system allocator after incrementing a counter.
// Note: This test file lives outside the `#![forbid(unsafe_code)]` library crate.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn inv01_zero_steady_state_allocations_per_3arm_event() {
    let cfg = TwinRolloutConfig {
        max_orders: 4096,
        grid_len: 1024,
        child_start_step: 5,
        child_end_step: 150,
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
    let mut scratch = vec![empty; 3];

    // Warm up a few steps.
    for _ in 0..8 {
        stepper.step_once(&mut scratch).expect("warmup step");
    }

    // Measure allocations strictly across 200 coupled 3-arm steps (600 arm events).
    let before = ALLOC_COUNT.load(Ordering::SeqCst);
    for _ in 0..200 {
        stepper.step_once(&mut scratch).expect("steady-state step");
    }
    let after = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "expected ZERO heap allocations across 200 coupled 3-arm steps, saw {}",
        after - before
    );
}
