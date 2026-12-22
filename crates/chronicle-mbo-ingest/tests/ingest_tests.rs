//! Integration tests for `chronicle-mbo-ingest` covering DBN sync roundtrip,
//! strict trailing causal normalizers (`INV-05`), and `chronicle.twin_path.v1`
//! Arrow IPC & Parquet serialization.

use std::time::{SystemTime, UNIX_EPOCH};

use chronicle_mbo_ingest::{
    ARM_BLIND, ARM_FREE, ARM_VISIBLE, DEPTH_LEVELS, DailyMarketStats, NormalizerError,
    TWIN_PATH_SCHEMA_ID, TwinStepRecord, build_twin_path_batch, compute_trailing_normalizer,
    generate_synthetic_day_history, generate_synthetic_mbo_events, read_dbn_zst_path,
    read_dbn_zst_summary, read_twin_path_ipc, write_synthetic_dbn_zst, write_twin_path_ipc,
    write_twin_path_parquet,
};

fn tmp_path(name: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    std::env::temp_dir().join(format!("chronicle_ingest_{name}_{nanos}"))
}

#[test]
fn dbn_zst_sync_roundtrip_preserves_fixed_point_and_ts_in_delta() {
    let path = tmp_path("sample.dbn.zst");
    let events = generate_synthetic_mbo_events(64, 12345, 1_766_413_800_000_000_000);
    write_synthetic_dbn_zst(&path, &events, "AAPL").expect("write dbn.zst");

    let decoded = read_dbn_zst_path(&path).expect("read dbn.zst");
    assert_eq!(decoded.len(), events.len());
    for (orig, dec) in events.iter().zip(decoded.iter()) {
        assert_eq!(dec.ts_event_ns, orig.ts_event_ns);
        assert_eq!(dec.ts_in_delta_ns, orig.ts_in_delta_ns);
        assert_eq!(dec.price_1e9, orig.price_1e9);
        assert_eq!(dec.size, orig.size);
        assert_eq!(dec.order_id, orig.order_id);
        assert_eq!(dec.action, orig.action);
        assert_eq!(dec.side, orig.side);
    }

    let summary = read_dbn_zst_summary(&path).expect("summary");
    assert_eq!(summary.event_count, 64);
    assert!(summary.min_ts_in_delta_ns >= 12_000);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn inv05_trailing_normalizer_is_strictly_causal() {
    let mut history = generate_synthetic_day_history(40, 8, 777);
    let norm_a = compute_trailing_normalizer(&history, 25, 20).expect("causal norm");
    assert_eq!(norm_a.window_start, 5);
    assert_eq!(norm_a.window_end, 25);

    // Mutate day 25 itself AND future days 26..39 drastically.
    for day in &mut history[25..] {
        day.adv *= 100.0;
        day.sigma_d *= 50.0;
        day.v_med *= 25.0;
    }
    let norm_b = compute_trailing_normalizer(&history, 25, 20).expect("causal norm after mutation");
    assert_eq!(norm_a.adv, norm_b.adv);
    assert_eq!(norm_a.sigma_d, norm_b.sigma_d);
    assert_eq!(norm_a.v_med, norm_b.v_med);
    assert_eq!(norm_a.intraday_profile, norm_b.intraday_profile);

    // Insufficient history (< 20 preceding days) must fail.
    let err = compute_trailing_normalizer(&history, 19, 20).expect_err("must reject <20 warmup");
    assert!(matches!(err, NormalizerError::MissingHistoryDay { .. }));

    // Duplicate day index must fail.
    let dup = DailyMarketStats {
        day_idx: 10,
        adv: 1.0,
        sigma_d: 0.01,
        v_med: 100.0,
        intraday_profile: vec![1.0; 8],
    };
    history.push(dup);
    let dup_err = compute_trailing_normalizer(&history, 25, 20).expect_err("must reject dup");
    assert!(matches!(
        dup_err,
        NormalizerError::DuplicateDay { day_idx: 10 }
    ));
}

#[test]
fn twin_path_v1_arrow_ipc_and_parquet_roundtrip() {
    let rows = vec![
        TwinStepRecord {
            ts_event_ns: 1_766_413_800_000_000_000,
            arm_id: ARM_FREE,
            mid_px_1e9: 100_000_000_000,
            efficient_px_1e9: 100_000_000_000,
            bid_depth_l1_l10: [300; DEPTH_LEVELS],
            ask_depth_l1_l10: [320; DEPTH_LEVELS],
            child_fill_qty: 0,
        },
        TwinStepRecord {
            ts_event_ns: 1_766_413_800_000_000_000,
            arm_id: ARM_VISIBLE,
            mid_px_1e9: 100_010_000_000,
            efficient_px_1e9: 100_003_500_000,
            bid_depth_l1_l10: [340; DEPTH_LEVELS],
            ask_depth_l1_l10: [280; DEPTH_LEVELS],
            child_fill_qty: 40,
        },
        TwinStepRecord {
            ts_event_ns: 1_766_413_800_000_000_000,
            arm_id: ARM_BLIND,
            mid_px_1e9: 100_001_000_000,
            efficient_px_1e9: 100_000_000_000,
            bid_depth_l1_l10: [300; DEPTH_LEVELS],
            ask_depth_l1_l10: [290; DEPTH_LEVELS],
            child_fill_qty: 40,
        },
    ];
    let batch = build_twin_path_batch(&rows).expect("build batch");
    assert_eq!(
        batch
            .schema()
            .metadata()
            .get("schema_id")
            .map(String::as_str),
        Some(TWIN_PATH_SCHEMA_ID)
    );

    let ipc_path = tmp_path("twin.arrow");
    write_twin_path_ipc(&batch, &ipc_path).expect("write ipc");
    let loaded = read_twin_path_ipc(&ipc_path).expect("read ipc");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].num_rows(), 3);
    assert_eq!(loaded[0].num_columns(), 7);

    let pq_path = tmp_path("twin.parquet");
    write_twin_path_parquet(&batch, &pq_path).expect("write parquet");
    assert!(std::fs::metadata(&pq_path).expect("meta").len() > 0);

    let _ = std::fs::remove_file(&ipc_path);
    let _ = std::fs::remove_file(&pq_path);
}
