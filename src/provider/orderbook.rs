//! # `provider/orderbook.rs`
//!
//! Locally maintained order-book state for a single instrument.
//!
//! The book is updated by feeding it [`BookSnapshot`] and [`BookDelta`]
//! events from the provider feed.  The engine holds one `OrderBook` per
//! subscribed symbol and queries it on every incoming trade to evaluate
//! the entry conditions.
//!
//! ## Internal storage layout
//!
//! Both sides are stored as `BTreeMap<PriceKey, Qty>`:
//!
//! ```text
//!  bids:  [ 29_990.0 → 0.5 ]  [ 29_995.0 → 1.2 ]  [ 30_000.0 → 2.0 ]
//!                                                      ↑ best bid (last)
//!
//!  asks:  [ 30_001.0 → 1.8 ]  [ 30_005.0 → 0.3 ]  [ 30_010.0 → 0.9 ]
//!           ↑ best ask (first)
//! ```
//!
//! `PriceKey` is a `u64` wrapping the IEEE 754 bit pattern of an `f64`
//! price.  For all positive finite values, this bit pattern is
//! monotonically ordered, so it serves as a `BTreeMap` key without any
//! extra crate.
//!
//! ## Strategy-relevant query
//!
//! [`OrderBook::passive_liquidity_ahead`] is the primary strategy hook:
//! given the direction of observed aggressive flow, it returns the total
//! resting quantity in the opposing top-N book levels — the wall the
//! aggressor would need to consume to move the price.

use std::collections::BTreeMap;

use super::providertypes::{
    BookDelta, BookLevel, BookSnapshot, Exchange, Price, ProviderError, Qty, SeqNum, Side, Symbol,
    TsMs,
};

// ────────────────────────────────────────────────────────────────
//  PriceKey
// ────────────────────────────────────────────────────────────────

/// An order-preserving `BTreeMap` key derived from a positive, finite
/// `f64` price.
///
/// For all positive finite IEEE 754 doubles the raw bit representation
/// increases monotonically with the numeric value, so comparing two
/// `u64` bit patterns is equivalent to comparing the original prices.
/// This lets us use prices as `BTreeMap` keys without floating-point
/// ordering issues and without pulling in an extra crate like
/// `ordered-float`.
///
/// # Safety contract
/// Callers must never construct a `PriceKey` from `NaN`, `±Inf`, or a
/// non-positive value.  The `debug_assert` in [`PriceKey::new`] catches
/// violations in debug builds.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct PriceKey(u64);

impl PriceKey {
    /// Construct from a positive, finite price.
    ///
    /// # Panics (debug only)
    /// Panics if `price` is not positive and finite.
    #[inline]
    fn new(price: Price) -> Self {
        debug_assert!(
            price.is_finite() && price > 0.0,
            "PriceKey requires a positive finite price, got {price}"
        );
        PriceKey(price.to_bits())
    }

    /// Recover the original price from the bit pattern.
    #[inline]
    fn to_price(self) -> Price {
        f64::from_bits(self.0)
    }
}

// ────────────────────────────────────────────────────────────────
//  OrderBook
// ────────────────────────────────────────────────────────────────

/// Locally maintained order book for a single instrument.
///
/// ## Lifecycle
///
/// 1. Create with [`OrderBook::new`] — starts **stale**.
/// 2. Call [`apply_snapshot`] when the feed delivers the initial full
///    book.  The book is no longer stale after this.
/// 3. Call [`apply_delta`] for every subsequent incremental update.
///    Returns an error if a sequence gap is detected; the caller must
///    then mark the book stale and wait for a new snapshot.
///
/// The engine must check [`is_stale`] before using any query results
/// for trading decisions.
///
/// [`apply_snapshot`]: OrderBook::apply_snapshot
/// [`apply_delta`]:    OrderBook::apply_delta
/// [`is_stale`]:       OrderBook::is_stale
pub struct OrderBook {
    /// The exchange this book belongs to.
    pub exchange: Exchange,
    /// The instrument symbol (e.g. `BTCUSDT`).
    pub symbol: Symbol,
    /// Sequence number of the most recently applied update.
    ///
    /// Used by [`apply_delta`] to detect gaps: the incoming delta's
    /// `prev_seq` must equal this field.
    pub seq: SeqNum,
    /// Server-side timestamp (milliseconds) of the last applied update.
    pub ts: TsMs,
    /// Bid side stored **ascending** by price.
    /// Best bid = **last** entry (`iter().next_back()`).
    bids: BTreeMap<PriceKey, Qty>,
    /// Ask side stored **ascending** by price.
    /// Best ask = **first** entry (`iter().next()`).
    asks: BTreeMap<PriceKey, Qty>,
    /// `true` if no valid snapshot has been applied yet, or if the last
    /// [`apply_delta`] returned a sequence-gap error.
    ///
    /// The engine must not trade on a stale book.
    pub is_stale: bool,
}

impl OrderBook {
    // ── Constructor ─────────────────────────────────────────────

    /// Create an empty, stale book for `symbol` on `exchange`.
    ///
    /// The book remains stale until [`apply_snapshot`] succeeds.
    ///
    /// [`apply_snapshot`]: OrderBook::apply_snapshot
    pub fn new(exchange: Exchange, symbol: Symbol) -> Self {
        Self {
            exchange,
            symbol,
            seq: 0,
            ts: 0,
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            is_stale: true,
        }
    }

    // ── Mutation ─────────────────────────────────────────────────

    /// Replace the entire book with a fresh snapshot.
    ///
    /// Discards all existing levels, rebuilds both sides from `snap`,
    /// updates `seq` and `ts`, and clears the `is_stale` flag.
    ///
    /// This is called:
    /// - On first subscription (initial full book from the exchange).
    /// - After any reconnect or sequence-gap recovery.
    pub fn apply_snapshot(&mut self, snap: BookSnapshot) {
        self.bids.clear();
        self.asks.clear();

        for level in &snap.bids {
            // Snapshots should not contain zero-qty levels, but guard anyway.
            if level.qty > 0.0 {
                self.bids.insert(PriceKey::new(level.price), level.qty);
            }
        }
        for level in &snap.asks {
            if level.qty > 0.0 {
                self.asks.insert(PriceKey::new(level.price), level.qty);
            }
        }

        self.seq = snap.seq;
        self.ts = snap.ts;
        self.is_stale = false;
    }

    /// Apply an incremental update to the book.
    ///
    /// Each level in the delta is an **upsert** (`qty > 0`) or a
    /// **deletion** (`qty == 0`).
    ///
    /// # Sequence validation
    ///
    /// The delta's `prev_seq` must equal the book's current `seq`.
    /// If it does not, returns [`ProviderError::SequenceGap`] without
    /// modifying any book state.  The caller should:
    /// 1. Set `is_stale = true`.
    /// 2. Trigger a feed reconnect to obtain a fresh snapshot.
    ///
    /// # Errors
    ///
    /// - [`ProviderError::SequenceGap`] — delta arrived out of order.
    pub fn apply_delta(&mut self, delta: BookDelta) -> Result<(), ProviderError> {
        if delta.prev_seq != self.seq {
            return Err(ProviderError::SequenceGap {
                expected: self.seq,
                received: delta.prev_seq,
            });
        }

        Self::upsert_levels(&mut self.bids, &delta.bids);
        Self::upsert_levels(&mut self.asks, &delta.asks);

        self.seq = delta.seq;
        self.ts = delta.ts;
        Ok(())
    }

    /// Apply a slice of levels (upserts or deletions) to one side.
    ///
    /// - `qty > 0` → insert or update the price level.
    /// - `qty == 0` → remove the price level entirely.
    fn upsert_levels(map: &mut BTreeMap<PriceKey, Qty>, levels: &[BookLevel]) {
        for level in levels {
            let key = PriceKey::new(level.price);
            if level.is_delete() {
                map.remove(&key);
            } else {
                map.insert(key, level.qty);
            }
        }
    }

    // ── Basic top-of-book queries ────────────────────────────────

    /// The current best bid (highest resting buy price), or `None` if
    /// the bid side is empty.
    pub fn best_bid(&self) -> Option<BookLevel> {
        self.bids.iter().next_back().map(|(k, &qty)| BookLevel {
            price: k.to_price(),
            qty,
        })
    }

    /// The current best ask (lowest resting sell price), or `None` if
    /// the ask side is empty.
    pub fn best_ask(&self) -> Option<BookLevel> {
        self.asks.iter().next().map(|(k, &qty)| BookLevel {
            price: k.to_price(),
            qty,
        })
    }

    /// The arithmetic mid-price `(best_bid + best_ask) / 2`, or `None`
    /// if either side is empty.
    pub fn mid_price(&self) -> Option<Price> {
        let bid = self.best_bid()?.price;
        let ask = self.best_ask()?.price;
        Some((bid + ask) / 2.0)
    }

    /// The absolute bid-ask spread `best_ask − best_bid`, or `None`
    /// if either side is empty.
    ///
    /// A wide spread may indicate low liquidity or stale data.
    pub fn spread(&self) -> Option<Price> {
        let bid = self.best_bid()?.price;
        let ask = self.best_ask()?.price;
        Some(ask - bid)
    }

    // ── Multi-level queries ──────────────────────────────────────

    /// Returns the top `n` resting levels on `side`, **best first**.
    ///
    /// - `Side::Buy`  (bids) → descending price order.
    /// - `Side::Sell` (asks) → ascending  price order.
    ///
    /// Returns fewer than `n` entries when the book has fewer levels.
    pub fn top_levels(&self, side: Side, n: usize) -> Vec<BookLevel> {
        match side {
            Side::Buy => self
                .bids
                .iter()
                .rev() // descending: best bid first
                .take(n)
                .map(|(k, &qty)| BookLevel {
                    price: k.to_price(),
                    qty,
                })
                .collect(),
            Side::Sell => self
                .asks
                .iter()
                .take(n) // ascending: best ask first
                .map(|(k, &qty)| BookLevel {
                    price: k.to_price(),
                    qty,
                })
                .collect(),
        }
    }

    /// Sum of `qty` across the top `n` levels of `side`.
    ///
    /// Returns the raw base-currency quantity, **not** notional value.
    /// Use [`passive_notional_ahead`] for notional.
    ///
    /// [`passive_notional_ahead`]: OrderBook::passive_notional_ahead
    pub fn total_qty_in_levels(&self, side: Side, n: usize) -> Qty {
        self.top_levels(side, n).iter().map(|l| l.qty).sum()
    }

    /// The number of distinct price levels currently in the book on
    /// `side`.
    pub fn depth(&self, side: Side) -> usize {
        match side {
            Side::Buy => self.bids.len(),
            Side::Sell => self.asks.len(),
        }
    }

    // ── Strategy queries ─────────────────────────────────────────

    /// Total **passive** quantity in the path of an aggressive order.
    ///
    /// This is the core book-thinness check for the entry condition.
    ///
    /// Given the direction of dominant aggressive flow, returns the
    /// summed resting quantity across the opposing top `levels` price
    /// levels — the liquidity the aggressor would need to consume to
    /// walk the price in their direction.
    ///
    /// | `aggressor_side` | Passive side queried | Interpretation              |
    /// |------------------|----------------------|-----------------------------|
    /// | `Buy`            | Asks (offer side)    | How much is blocking upward price movement?  |
    /// | `Sell`           | Bids (bid side)      | How much is blocking downward price movement? |
    ///
    /// A **small** return value → the path is thin → aggressive flow
    /// can move the price quickly → potential entry condition met.
    ///
    /// # Example
    /// ```rust
    /// // Watch the ask side if buying pressure is dominant.
    /// let ask_qty = book.passive_liquidity_ahead(Side::Buy, 20);
    /// if ask_qty < THIN_BOOK_THRESHOLD {
    ///     // Entry condition: book is thin ahead of the buyer
    /// }
    /// ```
    pub fn passive_liquidity_ahead(&self, aggressor_side: Side, levels: usize) -> Qty {
        // The passive side is opposite to the aggressor.
        self.total_qty_in_levels(aggressor_side.opposite(), levels)
    }

    /// Total **notional value** (quote currency) of the top `levels`
    /// passive levels ahead of `aggressor_side`.
    ///
    /// Computed as `Σ (price × qty)`.  Useful for comparing thinness
    /// across instruments with very different price scales (e.g.
    /// `BTCUSDT` vs `DOGEUSDT`).
    pub fn passive_notional_ahead(&self, aggressor_side: Side, levels: usize) -> f64 {
        self.top_levels(aggressor_side.opposite(), levels)
            .iter()
            .map(|l| l.price * l.qty)
            .sum()
    }

    /// Returns the individual passive levels ahead of `aggressor_side`,
    /// best first.
    ///
    /// Use this when the engine needs per-level granularity (e.g. to
    /// detect a single dominant wall that might absorb pressure).
    pub fn passive_levels_ahead(&self, aggressor_side: Side, levels: usize) -> Vec<BookLevel> {
        self.top_levels(aggressor_side.opposite(), levels)
    }
}
