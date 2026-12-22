//! Fixed-point Level-3 Market-by-Order event representation (`1e-9` prices).

use core::ffi::c_char;

use dbn::MboMsg;
use serde::{Deserialize, Serialize};

/// Databento fixed-point price denominator (`1.0 == 1_000_000_000`).
pub const PRICE_SCALE_1E9: i64 = 1_000_000_000;

/// Order side encoded from DBN `MboMsg::side`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MboSide {
    /// Buy side (`'B'`).
    Bid,
    /// Sell side (`'A'`).
    Ask,
    /// No side specified (`'N'` or unknown).
    None,
}

impl MboSide {
    /// Decode a DBN `c_char` side code.
    #[must_use]
    pub fn from_dbn_char(c: c_char) -> Self {
        match c as u8 {
            b'B' => Self::Bid,
            b'A' => Self::Ask,
            _ => Self::None,
        }
    }

    /// Encode back to a DBN `c_char` side code.
    #[must_use]
    pub const fn to_dbn_char(self) -> c_char {
        match self {
            Self::Bid => b'B' as c_char,
            Self::Ask => b'A' as c_char,
            Self::None => b'N' as c_char,
        }
    }
}

/// Event action encoded from DBN `MboMsg::action`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MboAction {
    /// Add a new order (`'A'`).
    Add,
    /// Cancel resting quantity (`'C'`).
    Cancel,
    /// Modify price and/or quantity (`'M'`).
    Modify,
    /// Clear the book (`'R'`).
    Clear,
    /// Aggressive trade (`'T'`).
    Trade,
    /// Passive fill notification (`'F'`).
    Fill,
    /// No-op or unknown (`'N'`).
    None,
}

impl MboAction {
    /// Decode a DBN `c_char` action code.
    #[must_use]
    pub fn from_dbn_char(c: c_char) -> Self {
        match c as u8 {
            b'A' => Self::Add,
            b'C' => Self::Cancel,
            b'M' => Self::Modify,
            b'R' => Self::Clear,
            b'T' => Self::Trade,
            b'F' => Self::Fill,
            _ => Self::None,
        }
    }

    /// Encode back to a DBN `c_char` action code.
    #[must_use]
    pub const fn to_dbn_char(self) -> c_char {
        match self {
            Self::Add => b'A' as c_char,
            Self::Cancel => b'C' as c_char,
            Self::Modify => b'M' as c_char,
            Self::Clear => b'R' as c_char,
            Self::Trade => b'T' as c_char,
            Self::Fill => b'F' as c_char,
            Self::None => b'N' as c_char,
        }
    }
}

/// Normalized fixed-point MBO event preserving `ts_in_delta` wire latency.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MboEvent {
    /// Matching-engine event timestamp in nanoseconds since UNIX epoch.
    pub ts_event_ns: i64,
    /// Capture-server receive timestamp in nanoseconds since UNIX epoch.
    pub ts_recv_ns: i64,
    /// Wire-to-matching-engine delta (`ts_recv - ts_send`) in nanoseconds.
    pub ts_in_delta_ns: i32,
    /// Instrument identifier.
    pub instrument_id: u32,
    /// Venue message sequence number.
    pub sequence: u32,
    /// Order identifier assigned at the venue.
    pub order_id: u64,
    /// Fixed-point price scaled by `1e9`.
    pub price_1e9: i64,
    /// Order quantity in shares/contracts.
    pub size: u32,
    /// Raw DBN flag byte.
    pub flags: u8,
    /// Order action.
    pub action: MboAction,
    /// Initiating side.
    pub side: MboSide,
}

impl From<&MboMsg> for MboEvent {
    fn from(msg: &MboMsg) -> Self {
        Self {
            ts_event_ns: msg.hd.ts_event as i64,
            ts_recv_ns: msg.ts_recv as i64,
            ts_in_delta_ns: msg.ts_in_delta,
            instrument_id: msg.hd.instrument_id,
            sequence: msg.sequence,
            order_id: msg.order_id,
            price_1e9: msg.price,
            size: msg.size,
            flags: msg.flags.raw(),
            action: MboAction::from_dbn_char(msg.action),
            side: MboSide::from_dbn_char(msg.side),
        }
    }
}

impl MboEvent {
    /// Convert this normalized event back into a `dbn::MboMsg` for offline fixtures.
    #[must_use]
    pub fn to_dbn_mbo_msg(self) -> MboMsg {
        let mut msg = MboMsg {
            order_id: self.order_id,
            price: self.price_1e9,
            size: self.size,
            flags: dbn::FlagSet::new(self.flags),
            channel_id: 0,
            action: self.action.to_dbn_char(),
            side: self.side.to_dbn_char(),
            ts_recv: self.ts_recv_ns.max(0) as u64,
            ts_in_delta: self.ts_in_delta_ns,
            sequence: self.sequence,
            ..Default::default()
        };
        msg.hd.instrument_id = self.instrument_id;
        msg.hd.ts_event = self.ts_event_ns.max(0) as u64;
        msg
    }
}
