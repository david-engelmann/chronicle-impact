//! Strict trailing causal normalizers over `[d - window, d - 1]` (`INV-05`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised when trailing causal normalization invariants are violated.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum NormalizerError {
    /// Window length was zero.
    #[error("normalization window must be >= 1, got {window}")]
    InvalidWindow {
        /// Invalid window value.
        window: usize,
    },
    /// Duplicate day index supplied.
    #[error("duplicate day index {day_idx}")]
    DuplicateDay {
        /// Conflicting day index.
        day_idx: i64,
    },
    /// One or more required strictly preceding days were missing.
    #[error("missing causal history day {missing_day} for target day {target_day}")]
    MissingHistoryDay {
        /// Target evaluation day `d`.
        target_day: i64,
        /// Missing day inside `[d - window, d - 1]`.
        missing_day: i64,
    },
    /// Realized intraday seasonality profiles had inconsistent lengths.
    #[error("inconsistent intraday profile length: expected {expected}, got {actual}")]
    ProfileLengthMismatch {
        /// Expected bucket count.
        expected: usize,
        /// Actual bucket count.
        actual: usize,
    },
    /// Non-positive or non-finite normalizer detected.
    #[error("normalizer field {field} must be strictly positive and finite")]
    NonPositiveValue {
        /// Name of invalid metric.
        field: &'static str,
    },
}

/// Realized daily microstructure summary statistics for one trading day.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DailyMarketStats {
    /// Monotonic trading-day index.
    pub day_idx: i64,
    /// Average daily volume (shares).
    pub adv: f64,
    /// Daily return volatility.
    pub sigma_d: f64,
    /// Median trade size.
    pub v_med: f64,
    /// Normalized intraday seasonality profile buckets.
    pub intraday_profile: Vec<f64>,
}

/// Causal trailing normalizer for day `d` computed strictly from `[d - window, d - 1]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrailingNormalizer {
    /// Target day index `d`.
    pub target_day_idx: i64,
    /// Inclusive start of trailing window (`d - window`).
    pub window_start: i64,
    /// Exclusive end of trailing window (`d`).
    pub window_end: i64,
    /// Trailing average daily volume.
    pub adv: f64,
    /// Trailing daily volatility.
    pub sigma_d: f64,
    /// Trailing median trade size.
    pub v_med: f64,
    /// Trailing mean intraday seasonality profile.
    pub intraday_profile: Vec<f64>,
}

/// Compute strictly causal normalizers for `target_day_idx` using only
/// trading days in `[target_day_idx - window, target_day_idx - 1]`.
///
/// # Errors
/// Returns [`NormalizerError`] if history is incomplete, duplicated, malformed,
/// or contains non-positive values.
pub fn compute_trailing_normalizer(
    daily_stats: &[DailyMarketStats],
    target_day_idx: i64,
    window: usize,
) -> Result<TrailingNormalizer, NormalizerError> {
    if window == 0 {
        return Err(NormalizerError::InvalidWindow { window });
    }

    let mut by_day: BTreeMap<i64, &DailyMarketStats> = BTreeMap::new();
    for stat in daily_stats {
        if by_day.insert(stat.day_idx, stat).is_some() {
            return Err(NormalizerError::DuplicateDay {
                day_idx: stat.day_idx,
            });
        }
    }

    let window_start = target_day_idx - (window as i64);
    let mut adv_sum = 0.0;
    let mut sigma_sum = 0.0;
    let mut v_meds = Vec::with_capacity(window);
    let mut profile_sum: Option<Vec<f64>> = None;

    for day in window_start..target_day_idx {
        debug_assert!(day < target_day_idx);
        let stat = by_day.get(&day).ok_or(NormalizerError::MissingHistoryDay {
            target_day: target_day_idx,
            missing_day: day,
        })?;
        adv_sum += stat.adv;
        sigma_sum += stat.sigma_d;
        v_meds.push(stat.v_med);

        match &mut profile_sum {
            None => profile_sum = Some(stat.intraday_profile.clone()),
            Some(acc) => {
                if acc.len() != stat.intraday_profile.len() {
                    return Err(NormalizerError::ProfileLengthMismatch {
                        expected: acc.len(),
                        actual: stat.intraday_profile.len(),
                    });
                }
                for (dst, src) in acc.iter_mut().zip(&stat.intraday_profile) {
                    *dst += *src;
                }
            }
        }
    }

    let denom = window as f64;
    let adv = adv_sum / denom;
    let sigma_d = sigma_sum / denom;
    v_meds.sort_by(|a, b| a.total_cmp(b));
    let mid = v_meds.len() / 2;
    let v_med = if v_meds.len().is_multiple_of(2) {
        0.5 * (v_meds[mid - 1] + v_meds[mid])
    } else {
        v_meds[mid]
    };

    if !adv.is_finite() || adv <= 0.0 {
        return Err(NormalizerError::NonPositiveValue { field: "adv" });
    }
    if !sigma_d.is_finite() || sigma_d <= 0.0 {
        return Err(NormalizerError::NonPositiveValue { field: "sigma_d" });
    }
    if !v_med.is_finite() || v_med <= 0.0 {
        return Err(NormalizerError::NonPositiveValue { field: "v_med" });
    }

    let mut intraday_profile = profile_sum.unwrap_or_default();
    for v in &mut intraday_profile {
        *v /= denom;
    }

    Ok(TrailingNormalizer {
        target_day_idx,
        window_start,
        window_end: target_day_idx,
        adv,
        sigma_d,
        v_med,
        intraday_profile,
    })
}
