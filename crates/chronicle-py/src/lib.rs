//! Zero-copy PyO3 0.30 + `pyo3-arrow` 0.21 bindings for `chronicle-impact`.

use arrow::ipc::reader::StreamReader;
use chronicle_mbo_ingest::{
    DailyMarketStats, build_twin_path_batch, compute_trailing_normalizer,
    generate_synthetic_mbo_events, read_dbn_zst_summary, validate_twin_path_batch,
    write_synthetic_dbn_zst,
};
use chronicle_twin_sim::{TwinRolloutConfig, TwinStepper};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyRecordBatch;
use std::io::Cursor;

/// Run a coupled 3-arm rollout in Rust and return a zero-copy `chronicle.twin_path.v1`
/// Arrow `RecordBatch` via the PyCapsule interface.
#[pyfunction]
#[pyo3(signature = (n_steps=120, seed=20261222, wire_latency_ns=2500000, child_slice_qty=40))]
fn run_twin_rollout_arrow(
    n_steps: usize,
    seed: u64,
    wire_latency_ns: i64,
    child_slice_qty: u64,
) -> PyResult<PyRecordBatch> {
    let cfg = TwinRolloutConfig {
        seed,
        wire_latency_ns,
        child_slice_qty,
        ..Default::default()
    };
    let mut stepper = TwinStepper::new(cfg).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let rows = stepper
        .run(n_steps)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let batch = build_twin_path_batch(&rows).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyRecordBatch::new(batch))
}

/// Generate a deterministic synthetic `.dbn.zst` MBO fixture file using `dbn = "0.74"`.
#[pyfunction]
#[pyo3(signature = (path, count=256, seed=20261222, symbol="AAPL"))]
fn generate_synthetic_dbn_fixture(
    path: String,
    count: usize,
    seed: u64,
    symbol: &str,
) -> PyResult<usize> {
    let events = generate_synthetic_mbo_events(count, seed, 1_766_413_800_000_000_000);
    write_synthetic_dbn_zst(&path, &events, symbol)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(events.len())
}

/// Decode and summarize a `.dbn.zst` file synchronously and return JSON.
#[pyfunction]
fn summarize_dbn_zst_json(path: String) -> PyResult<String> {
    let summary = read_dbn_zst_summary(&path).map_err(|e| PyValueError::new_err(e.to_string()))?;
    serde_json::to_string(&summary).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Compute strict trailing `[d - window, d - 1]` normalizers (`INV-05`) from JSON stats.
#[pyfunction]
#[pyo3(signature = (daily_stats_json, target_day_idx, window=20))]
fn compute_trailing_normalizer_json(
    daily_stats_json: &str,
    target_day_idx: i64,
    window: usize,
) -> PyResult<String> {
    let stats: Vec<DailyMarketStats> =
        serde_json::from_str(daily_stats_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let norm = compute_trailing_normalizer(&stats, target_day_idx, window)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    serde_json::to_string(&norm).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Validate raw Arrow IPC stream bytes against `chronicle.twin_path.v1`.
#[pyfunction]
fn validate_twin_path_ipc_bytes(payload: &[u8]) -> PyResult<usize> {
    let reader = StreamReader::try_new(Cursor::new(payload), None)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut rows = 0usize;
    for batch_res in reader {
        let batch = batch_res.map_err(|e| PyValueError::new_err(e.to_string()))?;
        validate_twin_path_batch(&batch).map_err(|e| PyValueError::new_err(e.to_string()))?;
        rows += batch.num_rows();
    }
    Ok(rows)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(run_twin_rollout_arrow, m)?)?;
    m.add_function(wrap_pyfunction!(generate_synthetic_dbn_fixture, m)?)?;
    m.add_function(wrap_pyfunction!(summarize_dbn_zst_json, m)?)?;
    m.add_function(wrap_pyfunction!(compute_trailing_normalizer_json, m)?)?;
    m.add_function(wrap_pyfunction!(validate_twin_path_ipc_bytes, m)?)?;
    Ok(())
}
