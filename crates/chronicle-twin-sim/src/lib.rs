//! Zero-allocation coupled 3-arm Common Random Numbers (`Free`, `Visible`,
//! `Blind`) order-book stepper wrapping `chronicle-core = "1.0.0"`, with
//! wire-to-matching-engine latency ring (`ts_in_delta`), live validity
//! bitmasks (`INV-03`), and a fast bilateral `QR-Hawkes-SSM` reference state.
//!
//! # Example
//!
//! ```
//! use chronicle_twin_sim::{TwinRolloutConfig, TwinStepper};
//!
//! let mut stepper = TwinStepper::new(TwinRolloutConfig::default()).expect("stepper init");
//! let rows = stepper.run(5).expect("rollout");
//! assert_eq!(rows.len(), 15);
//! ```

#![forbid(unsafe_code)]

pub mod book_engine;
pub mod hawkes_ssm;
pub mod latency_ring;
pub mod twin_stepper;

pub use book_engine::{
    BookEngine, EngineError, EngineOrderKind, ValidityMask, apply_validity_mask_f32,
};
pub use hawkes_ssm::{HAWKES_MODES, HawkesSsmParams, HawkesSsmState};
pub use latency_ring::{DelayedOrder, WireLatencyRing};
pub use twin_stepper::{TwinRolloutConfig, TwinStepper, run_parallel_rollouts};
