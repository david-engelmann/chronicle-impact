//! Canonical Apache Arrow schema and IPC/Parquet writers for
//! `chronicle.twin_path.v1` (shared contract with `panegrid`).

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{
    FixedSizeListBuilder, Int64Builder, RecordBatch, TimestampNanosecondBuilder, UInt8Builder,
};
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use arrow::ipc::reader::StreamReader;
use arrow::ipc::writer::StreamWriter;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical cross-repo schema identifier.
pub const TWIN_PATH_SCHEMA_ID: &str = "chronicle.twin_path.v1";

/// Number of L1..L10 depth levels per side.
pub const DEPTH_LEVELS: usize = 10;

/// Free-generation rollout arm identifier.
pub const ARM_FREE: u8 = 0;

/// Visible counterfactual metaorder arm identifier.
pub const ARM_VISIBLE: u8 = 1;

/// Blind simulator-only control arm identifier.
pub const ARM_BLIND: u8 = 2;

/// One row of the `chronicle.twin_path.v1` coupled rollout stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TwinStepRecord {
    /// Event timestamp in nanoseconds since UNIX epoch.
    pub ts_event_ns: i64,
    /// Counterfactual arm identifier (`0=Free`, `1=Visible`, `2=Blind`).
    pub arm_id: u8,
    /// Observed midprice scaled by `1e9`.
    pub mid_px_1e9: i64,
    /// Latent efficient-price anchor `S_tilde_t` scaled by `1e9`.
    pub efficient_px_1e9: i64,
    /// Resting bid depth at levels L1..L10.
    pub bid_depth_l1_l10: [i64; DEPTH_LEVELS],
    /// Resting ask depth at levels L1..L10.
    pub ask_depth_l1_l10: [i64; DEPTH_LEVELS],
    /// Executed child metaorder fill quantity at this step.
    pub child_fill_qty: i64,
}

/// Errors encountered building, validating, or persisting `chronicle.twin_path.v1`.
#[derive(Debug, Error)]
pub enum TwinPathSchemaError {
    /// Underlying Arrow error.
    #[error("arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    /// Underlying Parquet error.
    #[error("parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    /// Filesystem I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Schema invariant mismatch.
    #[error("schema validation failed: {0}")]
    Validation(String),
}

/// Return the canonical `chronicle.twin_path.v1` Arrow [`Schema`].
#[must_use]
pub fn twin_path_schema() -> Arc<Schema> {
    let mut metadata = HashMap::new();
    metadata.insert("schema_id".to_string(), TWIN_PATH_SCHEMA_ID.to_string());
    let depth_field = Arc::new(Field::new("item", DataType::Int64, false));
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new(
                "ts_event_ns",
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                false,
            ),
            Field::new("arm_id", DataType::UInt8, false),
            Field::new("mid_px_1e9", DataType::Int64, false),
            Field::new("efficient_px_1e9", DataType::Int64, false),
            Field::new(
                "bid_depth_l1_l10",
                DataType::FixedSizeList(Arc::clone(&depth_field), DEPTH_LEVELS as i32),
                false,
            ),
            Field::new(
                "ask_depth_l1_l10",
                DataType::FixedSizeList(depth_field, DEPTH_LEVELS as i32),
                false,
            ),
            Field::new("child_fill_qty", DataType::Int64, false),
        ],
        metadata,
    ))
}

/// Convert a slice of [`TwinStepRecord`] rows into an Arrow [`RecordBatch`].
///
/// # Errors
/// Returns [`TwinPathSchemaError`] if Arrow batch construction fails.
pub fn build_twin_path_batch(
    records: &[TwinStepRecord],
) -> Result<RecordBatch, TwinPathSchemaError> {
    let len = records.len();
    let mut ts = TimestampNanosecondBuilder::with_capacity(len);
    let mut arm = UInt8Builder::with_capacity(len);
    let mut mid = Int64Builder::with_capacity(len);
    let mut eff = Int64Builder::with_capacity(len);
    let mut bid = FixedSizeListBuilder::with_capacity(
        Int64Builder::with_capacity(len * DEPTH_LEVELS),
        DEPTH_LEVELS as i32,
        len,
    )
    .with_field(Field::new("item", DataType::Int64, false));
    let mut ask = FixedSizeListBuilder::with_capacity(
        Int64Builder::with_capacity(len * DEPTH_LEVELS),
        DEPTH_LEVELS as i32,
        len,
    )
    .with_field(Field::new("item", DataType::Int64, false));
    let mut fill = Int64Builder::with_capacity(len);

    for rec in records {
        ts.append_value(rec.ts_event_ns);
        arm.append_value(rec.arm_id);
        mid.append_value(rec.mid_px_1e9);
        eff.append_value(rec.efficient_px_1e9);
        bid.values().append_slice(&rec.bid_depth_l1_l10);
        bid.append(true);
        ask.values().append_slice(&rec.ask_depth_l1_l10);
        ask.append(true);
        fill.append_value(rec.child_fill_qty);
    }

    let schema = twin_path_schema();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(ts.finish()),
            Arc::new(arm.finish()),
            Arc::new(mid.finish()),
            Arc::new(eff.finish()),
            Arc::new(bid.finish()),
            Arc::new(ask.finish()),
            Arc::new(fill.finish()),
        ],
    )?;
    validate_twin_path_batch(&batch)?;
    Ok(batch)
}

/// Strictly validate column names, types, null-freedom, and `arm_id` values.
///
/// # Errors
/// Returns [`TwinPathSchemaError::Validation`] on any contract mismatch.
pub fn validate_twin_path_batch(batch: &RecordBatch) -> Result<(), TwinPathSchemaError> {
    let expected = twin_path_schema();
    let actual = batch.schema();
    if actual.fields().len() != expected.fields().len() {
        return Err(TwinPathSchemaError::Validation(format!(
            "expected {} columns, got {}",
            expected.fields().len(),
            actual.fields().len()
        )));
    }
    for (exp_field, act_field) in expected.fields().iter().zip(actual.fields().iter()) {
        if exp_field.name() != act_field.name() || exp_field.data_type() != act_field.data_type() {
            return Err(TwinPathSchemaError::Validation(format!(
                "field mismatch: expected ({}, {:?}), got ({}, {:?})",
                exp_field.name(),
                exp_field.data_type(),
                act_field.name(),
                act_field.data_type()
            )));
        }
    }
    for (idx, col) in batch.columns().iter().enumerate() {
        if col.null_count() > 0 {
            return Err(TwinPathSchemaError::Validation(format!(
                "column {} contains nulls",
                actual.field(idx).name()
            )));
        }
    }
    let arms = batch
        .column(1)
        .as_any()
        .downcast_ref::<arrow::array::UInt8Array>()
        .ok_or_else(|| TwinPathSchemaError::Validation("arm_id column is not UInt8".to_string()))?;
    for v in arms.values() {
        if *v > ARM_BLIND {
            return Err(TwinPathSchemaError::Validation(format!(
                "invalid arm_id {v}; expected 0, 1, or 2"
            )));
        }
    }
    Ok(())
}

/// Write a validated `chronicle.twin_path.v1` Arrow IPC stream file.
///
/// # Errors
/// Returns [`TwinPathSchemaError`] on validation or I/O failure.
pub fn write_twin_path_ipc(
    batch: &RecordBatch,
    path: impl AsRef<Path>,
) -> Result<(), TwinPathSchemaError> {
    validate_twin_path_batch(batch)?;
    let file = File::create(path)?;
    let mut writer = StreamWriter::try_new(file, &twin_path_schema())?;
    writer.write(batch)?;
    writer.finish()?;
    Ok(())
}

/// Read and validate all `chronicle.twin_path.v1` batches from an Arrow IPC stream.
///
/// # Errors
/// Returns [`TwinPathSchemaError`] on I/O, codec, or validation failure.
pub fn read_twin_path_ipc(path: impl AsRef<Path>) -> Result<Vec<RecordBatch>, TwinPathSchemaError> {
    let file = File::open(path)?;
    let reader = StreamReader::try_new(file, None)?;
    let mut batches = Vec::new();
    for item in reader {
        let batch = item?;
        validate_twin_path_batch(&batch)?;
        batches.push(batch);
    }
    Ok(batches)
}

/// Write a validated `chronicle.twin_path.v1` Parquet file with Zstd compression.
///
/// # Errors
/// Returns [`TwinPathSchemaError`] on validation, Parquet, or I/O failure.
pub fn write_twin_path_parquet(
    batch: &RecordBatch,
    path: impl AsRef<Path>,
) -> Result<(), TwinPathSchemaError> {
    validate_twin_path_batch(batch)?;
    let file = File::create(path)?;
    let props = WriterProperties::builder()
        .set_compression(parquet::basic::Compression::ZSTD(
            parquet::basic::ZstdLevel::try_new(3)?,
        ))
        .build();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props))?;
    writer.write(batch)?;
    let _ = writer.close()?;
    Ok(())
}
