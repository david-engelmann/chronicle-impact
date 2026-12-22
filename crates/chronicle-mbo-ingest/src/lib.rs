//! Synchronous Databento DBN/MBO ingestion, strict trailing causal
//! normalizers (`INV-05`), deterministic `SplitMix64` PRNG, and canonical
//! `chronicle.twin_path.v1` Apache Arrow / Parquet serialization.
//!
//! # Example
//!
//! ```
//! use chronicle_mbo_ingest::{compute_trailing_normalizer, generate_synthetic_day_history};
//!
//! let days = generate_synthetic_day_history(25, 8, 42);
//! let norm = compute_trailing_normalizer(&days, 20, 20).expect("causal normalizer");
//! assert_eq!(norm.window_start, 0);
//! assert_eq!(norm.window_end, 20);
//! ```

#![forbid(unsafe_code)]

pub mod arrow_schema;
pub mod dbn_reader;
pub mod mbo;
pub mod normalizer;
pub mod rng;
pub mod synthetic;

pub use arrow_schema::{
    ARM_BLIND, ARM_FREE, ARM_VISIBLE, DEPTH_LEVELS, TWIN_PATH_SCHEMA_ID, TwinStepRecord,
    build_twin_path_batch, read_twin_path_ipc, twin_path_schema, validate_twin_path_batch,
    write_twin_path_ipc, write_twin_path_parquet,
};
pub use dbn_reader::{
    DbnIngestError, DbnSummary, read_dbn_bytes, read_dbn_zst_path, read_dbn_zst_summary,
    write_synthetic_dbn_zst,
};
pub use mbo::{MboAction, MboEvent, MboSide, PRICE_SCALE_1E9};
pub use normalizer::{
    DailyMarketStats, NormalizerError, TrailingNormalizer, compute_trailing_normalizer,
};
pub use rng::SplitMix64;
pub use synthetic::{generate_synthetic_day_history, generate_synthetic_mbo_events};
