//! Fixed-capacity wire-to-matching-engine latency ring buffer (`ts_in_delta`).
//!
//! Zero steady-state heap allocations: backing storage is allocated once at
//! construction and reused as a circular ring indexed by arrival deadline.

/// Child metaorder slice waiting in flight on the wire (`ts_in_delta_ns`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DelayedOrder {
    /// Timestamp (ns) when the order arrives at the matching engine.
    pub arrive_ts_ns: i64,
    /// Order side (`0=Bid`, `1=Ask`).
    pub side: u8,
    /// Quantity to inject.
    pub qty: u64,
    /// Optional limit price in quote units (`0` means aggressive marketable).
    pub limit_price: u64,
}

/// Zero-allocation circular ring storing delayed in-flight orders.
pub struct WireLatencyRing {
    slots: Vec<Option<DelayedOrder>>,
    len: usize,
    cursor: usize,
    default_latency_ns: i64,
}

impl WireLatencyRing {
    /// Allocate a fixed-capacity ring buffer with the given default wire latency (ns).
    #[must_use]
    pub fn new(capacity: usize, default_latency_ns: i64) -> Self {
        let cap = capacity.max(1);
        Self {
            slots: vec![None; cap],
            len: 0,
            cursor: 0,
            default_latency_ns: default_latency_ns.max(0),
        }
    }

    /// Configured default wire-to-matching-engine latency in nanoseconds.
    #[must_use]
    pub const fn default_latency_ns(&self) -> i64 {
        self.default_latency_ns
    }

    /// Number of currently in-flight orders.
    #[must_use]
    pub const fn in_flight(&self) -> usize {
        self.len
    }

    /// Clear all in-flight orders without freeing backing memory.
    pub fn clear(&mut self) {
        self.slots.fill(None);
        self.len = 0;
        self.cursor = 0;
    }

    /// Schedule an order to arrive at `send_ts_ns + latency_ns`.
    /// Returns `false` if the fixed ring is full (no allocation is ever performed).
    pub fn push(
        &mut self,
        send_ts_ns: i64,
        latency_ns: i64,
        side: u8,
        qty: u64,
        limit_price: u64,
    ) -> bool {
        if self.len == self.slots.len() {
            return false;
        }
        let arrive_ts_ns = send_ts_ns.saturating_add(latency_ns.max(0));
        let cap = self.slots.len();
        for offset in 0..cap {
            let idx = (self.cursor + offset) % cap;
            if self.slots[idx].is_none() {
                self.slots[idx] = Some(DelayedOrder {
                    arrive_ts_ns,
                    side,
                    qty,
                    limit_price,
                });
                self.len += 1;
                return true;
            }
        }
        false
    }

    /// Pop the next ready order with `arrive_ts_ns <= now_ts_ns`, if any.
    pub fn pop_ready(&mut self, now_ts_ns: i64) -> Option<DelayedOrder> {
        if self.len == 0 {
            return None;
        }
        let cap = self.slots.len();
        let mut best_idx: Option<usize> = None;
        let mut best_ts = i64::MAX;
        for offset in 0..cap {
            let idx = (self.cursor + offset) % cap;
            if let Some(ord) = self.slots[idx]
                && ord.arrive_ts_ns <= now_ts_ns
                && ord.arrive_ts_ns < best_ts
            {
                best_ts = ord.arrive_ts_ns;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            let ord = self.slots[idx].take();
            self.len -= 1;
            self.cursor = (idx + 1) % cap;
            return ord;
        }
        None
    }
}
