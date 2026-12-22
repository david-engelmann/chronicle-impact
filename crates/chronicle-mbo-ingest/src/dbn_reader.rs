//! Synchronous DBN and `.dbn.zst` reader/writer built on `dbn = "0.74"`.
//!
//! Intentionally avoids async runtimes (`tokio`, `reqwest`) in core crates.

use std::fs::File;
use std::io::{BufWriter, Cursor};
use std::path::Path;

use dbn::decode::DecodeRecord;
use dbn::decode::dbn::Decoder;
use dbn::encode::EncodeRecord;
use dbn::encode::dbn::Encoder;
use dbn::{MboMsg, Metadata, SType, Schema};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::mbo::{MboAction, MboEvent};

/// Errors produced while reading or writing DBN MBO feeds.
#[derive(Debug, Error)]
pub enum DbnIngestError {
    /// Underlying DBN codec error.
    #[error("dbn codec error: {0}")]
    Dbn(#[from] dbn::Error),
    /// Filesystem I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Summary statistics extracted from a `.dbn.zst` MBO file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DbnSummary {
    /// Total MBO records decoded.
    pub event_count: usize,
    /// Add record count.
    pub add_count: usize,
    /// Cancel record count.
    pub cancel_count: usize,
    /// Modify record count.
    pub modify_count: usize,
    /// Trade/Fill record count.
    pub trade_count: usize,
    /// Minimum observed `ts_in_delta` (ns).
    pub min_ts_in_delta_ns: i32,
    /// Maximum observed `ts_in_delta` (ns).
    pub max_ts_in_delta_ns: i32,
    /// Mean observed `ts_in_delta` (ns).
    pub mean_ts_in_delta_ns: f64,
    /// First event timestamp (ns).
    pub first_ts_event_ns: i64,
    /// Last event timestamp (ns).
    pub last_ts_event_ns: i64,
}

/// Decode all `MboMsg` records from a `.dbn.zst` file synchronously.
///
/// # Errors
/// Returns [`DbnIngestError`] on I/O or codec failure.
pub fn read_dbn_zst_path(path: impl AsRef<Path>) -> Result<Vec<MboEvent>, DbnIngestError> {
    let mut decoder = Decoder::from_zstd_file(path)?;
    decode_all_mbo(&mut decoder)
}

/// Decode all `MboMsg` records from an in-memory uncompressed DBN byte slice.
///
/// # Errors
/// Returns [`DbnIngestError`] on codec failure.
pub fn read_dbn_bytes(bytes: &[u8]) -> Result<Vec<MboEvent>, DbnIngestError> {
    let mut decoder = Decoder::new(Cursor::new(bytes))?;
    decode_all_mbo(&mut decoder)
}

/// Summarize a `.dbn.zst` MBO file without retaining all events in memory.
///
/// # Errors
/// Returns [`DbnIngestError`] on I/O or codec failure.
pub fn read_dbn_zst_summary(path: impl AsRef<Path>) -> Result<DbnSummary, DbnIngestError> {
    let mut decoder = Decoder::from_zstd_file(path)?;
    let mut event_count = 0usize;
    let mut add_count = 0usize;
    let mut cancel_count = 0usize;
    let mut modify_count = 0usize;
    let mut trade_count = 0usize;
    let mut min_delta = i32::MAX;
    let mut max_delta = i32::MIN;
    let mut sum_delta = 0i128;
    let mut first_ts = 0i64;
    let mut last_ts = 0i64;

    while let Some(msg) = decoder.decode_record::<MboMsg>()? {
        let ev = MboEvent::from(msg);
        if event_count == 0 {
            first_ts = ev.ts_event_ns;
        }
        last_ts = ev.ts_event_ns;
        event_count += 1;
        match ev.action {
            MboAction::Add => add_count += 1,
            MboAction::Cancel => cancel_count += 1,
            MboAction::Modify => modify_count += 1,
            MboAction::Trade | MboAction::Fill => trade_count += 1,
            MboAction::Clear | MboAction::None => {}
        }
        min_delta = min_delta.min(ev.ts_in_delta_ns);
        max_delta = max_delta.max(ev.ts_in_delta_ns);
        sum_delta += i128::from(ev.ts_in_delta_ns);
    }

    if event_count == 0 {
        return Ok(DbnSummary {
            event_count: 0,
            add_count: 0,
            cancel_count: 0,
            modify_count: 0,
            trade_count: 0,
            min_ts_in_delta_ns: 0,
            max_ts_in_delta_ns: 0,
            mean_ts_in_delta_ns: 0.0,
            first_ts_event_ns: 0,
            last_ts_event_ns: 0,
        });
    }

    Ok(DbnSummary {
        event_count,
        add_count,
        cancel_count,
        modify_count,
        trade_count,
        min_ts_in_delta_ns: min_delta,
        max_ts_in_delta_ns: max_delta,
        mean_ts_in_delta_ns: (sum_delta as f64) / (event_count as f64),
        first_ts_event_ns: first_ts,
        last_ts_event_ns: last_ts,
    })
}

/// Write normalized `MboEvent` records into a Zstd-compressed `.dbn.zst` file.
///
/// # Errors
/// Returns [`DbnIngestError`] on I/O or codec failure.
pub fn write_synthetic_dbn_zst(
    path: impl AsRef<Path>,
    events: &[MboEvent],
    symbol: &str,
) -> Result<(), DbnIngestError> {
    let start_ts = events.first().map_or(0u64, |e| e.ts_event_ns.max(0) as u64);
    let metadata = Metadata::builder()
        .dataset("XNAS.ITCH")
        .schema(Some(Schema::Mbo))
        .start(start_ts)
        .stype_in(Some(SType::RawSymbol))
        .stype_out(SType::InstrumentId)
        .symbols(vec![symbol.to_string()])
        .build();

    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let mut encoder = Encoder::with_zstd(writer, &metadata)?;
    for ev in events {
        let msg = ev.to_dbn_mbo_msg();
        encoder.encode_record(&msg)?;
    }
    encoder.flush()?;
    Ok(())
}

fn decode_all_mbo<R>(decoder: &mut Decoder<R>) -> Result<Vec<MboEvent>, DbnIngestError>
where
    R: std::io::Read,
{
    let mut out = Vec::new();
    while let Some(msg) = decoder.decode_record::<MboMsg>()? {
        out.push(MboEvent::from(msg));
    }
    Ok(out)
}
