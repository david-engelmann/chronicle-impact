//! Zero-allocation `BookEngine` adapter over `chronicle-core = "1.0.0"`.
//!
//! Supports `Add`, `Cancel`, `Modify` (qty decrease preserves FIFO priority;
//! qty increase or price change moves to tail), `Iceberg`, `PostOnly`, `Ioc`,
//! and `Fok`, plus live book-validity bitmask computation (`INV-03`).

use chronicle_core::{
    Book, BookConfig, BookError, DepthLevel, EventBuffer, ExecutionEvent, OrderId, OrderType,
    ParticipantId, Side, StpPolicy,
};
use chronicle_mbo_ingest::DEPTH_LEVELS;
use thiserror::Error;

/// Errors returned by [`BookEngine`] operations.
#[derive(Debug, Error)]
pub enum EngineError {
    /// Error emitted by the underlying `chronicle_core::Book`.
    #[error("book error: {0}")]
    Book(#[from] BookError),
    /// Invalid order kind parameters (e.g., iceberg display qty outside `1..=qty`).
    #[error("invalid order parameters: {0}")]
    InvalidParams(&'static str),
}

/// Order kinds exposed by the zero-allocation [`BookEngine`] adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineOrderKind {
    /// Standard resting limit order.
    Limit,
    /// Immediate-or-Cancel.
    Ioc,
    /// Fill-or-Kill (atomic preflight).
    Fok,
    /// Post-Only (rejected if crossing opposite best).
    PostOnly,
    /// Iceberg order displaying `display_qty` and replenishing from hidden reserve.
    Iceberg {
        /// Displayed peak slice size (`1..=qty`).
        display_qty: u64,
    },
}

impl EngineOrderKind {
    const fn to_core(self) -> OrderType {
        match self {
            Self::Limit => OrderType::Limit,
            Self::Ioc => OrderType::Ioc,
            Self::Fok => OrderType::Fok,
            Self::PostOnly => OrderType::PostOnly,
            Self::Iceberg { display_qty } => OrderType::Iceberg { display_qty },
        }
    }
}

/// Live order-book validity bitmask computed before logit sampling (`INV-03`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidityMask {
    /// Whether canceling resting bid liquidity is valid (`best_bid_qty > 0`).
    pub can_cancel_bid: bool,
    /// Whether canceling resting ask liquidity is valid (`best_ask_qty > 0`).
    pub can_cancel_ask: bool,
    /// Maximum valid cancel quantity at best bid.
    pub max_cancel_bid_qty: u64,
    /// Maximum valid cancel quantity at best ask.
    pub max_cancel_ask_qty: u64,
    /// Whether a `PostOnly` bid at the candidate price avoids crossing best ask.
    pub can_post_only_bid: bool,
    /// Whether a `PostOnly` ask at the candidate price avoids crossing best bid.
    pub can_post_only_ask: bool,
    /// Whether candidate order size is strictly positive.
    pub size_positive: bool,
    /// Whether queue-quantile sampling is valid on bid side (level non-empty).
    pub queue_quantile_bid_valid: bool,
    /// Whether queue-quantile sampling is valid on ask side (level non-empty).
    pub queue_quantile_ask_valid: bool,
}

/// Mask invalid logits strictly to `f32::NEG_INFINITY` prior to Gumbel-Max (`INV-03`).
pub fn apply_validity_mask_f32(logits: &mut [f32], valid: &[bool]) {
    assert_eq!(logits.len(), valid.len(), "logit/mask length mismatch");
    for (logit, &ok) in logits.iter_mut().zip(valid.iter()) {
        if !ok {
            *logit = f32::NEG_INFINITY;
        }
    }
}

/// Zero-allocation wrapper over `chronicle_core::Book` with reusable scratch buffers.
pub struct BookEngine {
    book: Book,
    events_storage: Vec<ExecutionEvent>,
    bid_scratch: [DepthLevel; DEPTH_LEVELS],
    ask_scratch: [DepthLevel; DEPTH_LEVELS],
    config: BookConfig,
    last_fill_qty: u64,
}

impl BookEngine {
    /// Construct a new pre-allocated [`BookEngine`] with fixed capacities.
    ///
    /// # Errors
    /// Returns [`EngineError::Book`] if `config` fails `chronicle_core` validation.
    pub fn new(config: BookConfig, event_capacity: usize) -> Result<Self, EngineError> {
        let book = Book::new(config)?;
        let empty = DepthLevel {
            price: 0,
            total_qty: 0,
            order_count: 0,
        };
        Ok(Self {
            book,
            events_storage: Vec::with_capacity(event_capacity.max(64)),
            bid_scratch: [empty; DEPTH_LEVELS],
            ask_scratch: [empty; DEPTH_LEVELS],
            config,
            last_fill_qty: 0,
        })
    }

    /// Build a standard engine suitable for equities tick grids (`$0.01` ticks).
    ///
    /// # Errors
    /// Returns [`EngineError::Book`] if config validation fails.
    pub fn new_default(
        max_orders: u32,
        grid_len: u32,
        grid_start_tick: u64,
    ) -> Result<Self, EngineError> {
        Self::new(
            BookConfig {
                max_orders,
                grid_len,
                tick_size: 1,
                grid_start_tick,
                default_stp: StpPolicy::CancelIncoming,
            },
            512,
        )
    }

    /// Return the configured tick size (quote units per tick).
    #[must_use]
    pub const fn tick_size(&self) -> u64 {
        self.config.tick_size
    }

    /// Return the grid start tick.
    #[must_use]
    pub const fn grid_start_tick(&self) -> u64 {
        self.config.grid_start_tick
    }

    /// Return the highest valid raw price on the grid.
    #[must_use]
    pub fn max_price(&self) -> u64 {
        self.config.max_price().unwrap_or(self.config.min_price())
    }

    /// Clamp a candidate tick into the live grid bounds without allocating.
    #[must_use]
    pub fn clamp_price(&self, price: u64) -> u64 {
        let min_p = self.config.min_price();
        let max_p = self.max_price();
        price.clamp(min_p, max_p)
    }

    /// Best bid `(price, total_qty)`, if any.
    #[must_use]
    pub fn best_bid(&self) -> Option<(u64, u64)> {
        self.book.best_bid()
    }

    /// Best ask `(price, total_qty)`, if any.
    #[must_use]
    pub fn best_ask(&self) -> Option<(u64, u64)> {
        self.book.best_ask()
    }

    /// Current spread in quote units, if both sides are populated.
    #[must_use]
    pub fn spread(&self) -> Option<u64> {
        self.book.spread()
    }

    /// Midprice in quote units (`f64`), if both sides are populated.
    #[must_use]
    pub fn mid_price(&self) -> Option<f64> {
        let (bid, _) = self.best_bid()?;
        let (ask, _) = self.best_ask()?;
        Some(0.5 * ((bid as f64) + (ask as f64)))
    }

    /// Return the total traded quantity emitted by the most recent command.
    #[must_use]
    pub const fn last_fill_qty(&self) -> u64 {
        self.last_fill_qty
    }

    /// Return the total count of live orders currently resting.
    #[must_use]
    pub fn get_order_qty(&self, order_id: u64) -> Option<u64> {
        self.book.get_order(OrderId(order_id)).map(|o| o.qty)
    }

    /// Return the order ids at a price level in FIFO head-to-tail priority order.
    ///
    /// # Errors
    /// Returns [`EngineError::Book`] if `price` is off-grid.
    pub fn fifo_order_ids_at(&self, side: Side, price: u64) -> Result<Vec<u64>, EngineError> {
        let iter = self.book.orders_at_side(side, price)?;
        Ok(iter.map(|o| o.order_id.0).collect())
    }

    /// Submit a new order (`Limit`, `Ioc`, `Fok`, `PostOnly`, or `Iceberg`).
    /// Performs zero heap allocations in steady state.
    ///
    /// # Errors
    /// Returns [`EngineError`] if preflight rejects the order atomically.
    pub fn add_order(
        &mut self,
        order_id: u64,
        participant_id: u32,
        side: Side,
        kind: EngineOrderKind,
        price: u64,
        qty: u64,
    ) -> Result<u64, EngineError> {
        self.events_storage.clear();
        let mut events = EventBuffer::new(&mut self.events_storage);
        self.book.add_order(
            OrderId(order_id),
            ParticipantId(participant_id),
            side,
            kind.to_core(),
            price,
            qty,
            None,
            &mut events,
        )?;
        let mut filled = 0u64;
        for ev in events.written() {
            if let ExecutionEvent::Trade { qty: tq, .. } = ev {
                filled += *tq;
            }
        }
        self.last_fill_qty = filled;
        Ok(filled)
    }

    /// Cancel a live order by id with zero heap allocation.
    ///
    /// # Errors
    /// Returns [`EngineError::Book`] if the order is not live.
    pub fn cancel_order(&mut self, order_id: u64) -> Result<(), EngineError> {
        self.events_storage.clear();
        let mut events = EventBuffer::new(&mut self.events_storage);
        let _ = self.book.cancel_order(OrderId(order_id), &mut events)?;
        self.last_fill_qty = 0;
        Ok(())
    }

    /// Modify a resting order's price and/or quantity.
    /// Decreasing quantity at the same price preserves FIFO priority; increasing
    /// quantity or changing price moves the order to the tail of its level.
    ///
    /// # Errors
    /// Returns [`EngineError::Book`] if validation or preflight fails.
    pub fn modify_order(
        &mut self,
        order_id: u64,
        new_price: u64,
        new_qty: u64,
    ) -> Result<(), EngineError> {
        self.events_storage.clear();
        let mut events = EventBuffer::new(&mut self.events_storage);
        let _ = self
            .book
            .amend_order(OrderId(order_id), new_price, new_qty, &mut events)?;
        self.last_fill_qty = 0;
        Ok(())
    }

    /// Snapshot top-10 visible depths per side into caller-owned arrays without allocating.
    pub fn snapshot_depths(
        &mut self,
        bid_out: &mut [i64; DEPTH_LEVELS],
        ask_out: &mut [i64; DEPTH_LEVELS],
    ) {
        let nb = self
            .book
            .depth(Side::Bid, DEPTH_LEVELS, &mut self.bid_scratch);
        let na = self
            .book
            .depth(Side::Ask, DEPTH_LEVELS, &mut self.ask_scratch);
        for (i, slot) in bid_out.iter_mut().enumerate() {
            *slot = if i < nb {
                self.bid_scratch[i].total_qty as i64
            } else {
                0
            };
        }
        for (i, slot) in ask_out.iter_mut().enumerate() {
            *slot = if i < na {
                self.ask_scratch[i].total_qty as i64
            } else {
                0
            };
        }
    }

    /// Compute the live [`ValidityMask`] prior to logit sampling (`INV-03`).
    #[must_use]
    pub fn validity_mask(&self, candidate_price: u64, candidate_size: u64) -> ValidityMask {
        let best_bid = self.book.best_bid();
        let best_ask = self.book.best_ask();
        let max_cancel_bid_qty = best_bid.map_or(0, |(_, q)| q);
        let max_cancel_ask_qty = best_ask.map_or(0, |(_, q)| q);
        let can_post_only_bid = best_ask.is_none_or(|(ask_p, _)| candidate_price < ask_p);
        let can_post_only_ask = best_bid.is_none_or(|(bid_p, _)| candidate_price > bid_p);
        ValidityMask {
            can_cancel_bid: max_cancel_bid_qty > 0,
            can_cancel_ask: max_cancel_ask_qty > 0,
            max_cancel_bid_qty,
            max_cancel_ask_qty,
            can_post_only_bid,
            can_post_only_ask,
            size_positive: candidate_size > 0,
            queue_quantile_bid_valid: max_cancel_bid_qty > 0,
            queue_quantile_ask_valid: max_cancel_ask_qty > 0,
        }
    }

    /// Borrow the underlying `chronicle_core::Book` for invariant checks or queries.
    #[must_use]
    pub const fn inner(&self) -> &Book {
        &self.book
    }
}
