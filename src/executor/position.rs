//! # `executor/position.rs`
//!
//! Tracks open position state: direction, entry price, size, and
//! unrealised / realised PnL.
//!
//! ## Position lifecycle
//!
//! ```text
//!  Entry signal  →  Position opened  →  [mark-to-market updates]
//!                                        →  Exit signal  →  Position closed
//! ```

use std::time::Instant;

use crate::executor::clientexec::executor::now_secs;
use crate::executor::FillEvent;
use crate::provider::providertypes::{Price, Qty, Side, Symbol};

/// A live position.
#[derive(Debug, Clone)]
pub struct Position {
    /// Trading pair.
    pub symbol: Symbol,
    /// Direction.
    pub side: Side,
    /// Total filled quantity.
    pub qty: Qty,
    /// Average entry price (weighted).
    pub entry_price: Price,
    /// Price of the most recent fill.
    pub last_price: Price,
    /// Timestamp when the position was opened (monotonic).
    pub opened_at: Instant,
    /// Wall-clock timestamp (UTC seconds) when the position was opened.
    pub opened_at_secs: u64,
    /// Timestamp of the last update.
    pub updated_at: Instant,
    /// Cumulative trading fees paid while building this position.
    pub fees: Qty,
    /// Number of fills used to build this position.
    pub fill_count: u32,
}

impl Position {
    /// Create a new position from the first fill.
    pub fn new(symbol: Symbol, side: Side, qty: Qty, price: Price, fee: Qty) -> Self {
        let now = Instant::now();
        Self {
            symbol,
            side,
            qty,
            entry_price: price,
            last_price: price,
            opened_at: now,
            updated_at: now,
            fees: fee,
            fill_count: 1,
            opened_at_secs: now_secs(),
        }
    }

    /// Add to the position (scale-in or multiple fills).
    ///
    /// Recomputes the volume-weighted average entry price.
    pub fn add_fill(&mut self, qty: Qty, price: Price, fee: Qty) {
        let total_value = (self.qty * self.entry_price) + (qty * price);
        self.qty += qty;
        self.entry_price = total_value / self.qty;
        self.last_price = price;
        self.fees += fee;
        self.fill_count += 1;
        self.updated_at = Instant::now();
    }

    /// Mark-to-market: update the last price.
    pub fn update_price(&mut self, price: Price) {
        self.last_price = price;
        self.updated_at = Instant::now();
    }

    /// Unrealised PnL assuming a full exit at `exit_price`.
    ///
    /// For a long: `(exit_price − entry_price) × qty − fees`
    /// For a short: `(entry_price − exit_price) × qty − fees`
    pub fn unrealised_pnl(&self, exit_price: Price) -> Price {
        let gross = match self.side {
            Side::Buy => (exit_price - self.entry_price) * self.qty,
            Side::Sell => (self.entry_price - exit_price) * self.qty,
        };
        gross - self.fees
    }

    /// Unrealised PnL at the current mark price.
    pub fn current_pnl(&self) -> Price {
        self.unrealised_pnl(self.last_price)
    }

    /// Estimated notional value of the position.
    pub fn notional(&self) -> Price {
        self.qty * self.last_price
    }

    /// Estimated break-even price including fees.
    pub fn break_even_price(&self) -> Price {
        if self.qty == 0.0 {
            return 0.0;
        }
        let fee_adj = self.fees / self.qty;
        match self.side {
            Side::Buy => self.entry_price + fee_adj,
            Side::Sell => self.entry_price - fee_adj,
        }
    }
}

/// Manages the position state for a single symbol.
#[derive(Debug, Clone)]
pub struct PositionManager {
    symbol: Symbol,
    pub current: Option<Position>,
    closed: Vec<ClosedPosition>,
}

impl PositionManager {
    /// Create a new position manager for `symbol`.
    pub fn new(symbol: Symbol) -> Self {
        Self {
            symbol,
            current: None,
            closed: Vec::new(),
        }
    }

    /// Apply a fill to the position.
    ///
    /// If no position is open, opens a new one.
    /// If a position is open and the fill is in the same direction,
    /// adds to it.  If it is in the opposite direction, reduces or
    /// closes the position.
    pub fn apply_fill(&mut self, fill: &FillEvent) {
        if let Some(ref mut pos) = self.current {
            if pos.side == fill.side {
                pos.add_fill(fill.qty, fill.price, fill.fee);
            } else {
                // Opposite side — reduce or close.
                if fill.qty >= pos.qty {
                    // Full close (or over-close — handled as full close).
                    self.closed
                        .push(ClosedPosition::from_position(pos, fill.price, fill.fee));
                    self.current = None;
                } else {
                    // Partial close.
                    let remaining_qty = pos.qty - fill.qty;
                    self.closed.push(ClosedPosition {
                        symbol: pos.symbol.clone(),
                        side: pos.side,
                        qty: fill.qty,
                        entry_price: pos.entry_price,
                        exit_price: fill.price,
                        pnl: pos.unrealised_pnl(fill.price) * (fill.qty / pos.qty),
                        fees: fill.fee,
                        opened_at: pos.opened_at,
                        closed_at: Instant::now(),
                        is_win: None,
                    });
                    pos.qty = remaining_qty;
                    pos.updated_at = Instant::now();
                }
            }
        } else {
            // Open a new position.
            self.current = Some(Position::new(
                fill.symbol.clone(),
                fill.side,
                fill.qty,
                fill.price,
                fill.fee,
            ));
        }
    }

    /// Close the current position at `exit_price`.
    pub fn close_position(&mut self, exit_price: Price) {
        if let Some(pos) = self.current.take() {
            self.closed
                .push(ClosedPosition::from_position(&pos, exit_price, 0.0));
        }
    }

    /// Returns a reference to the current open position, if any.
    pub fn current(&self) -> Option<&Position> {
        self.current.as_ref()
    }

    /// Returns the total unrealised PnL of the current position.
    pub fn unrealised_pnl(&self) -> Price {
        self.current
            .as_ref()
            .map(|p| p.current_pnl())
            .unwrap_or(0.0)
    }

    /// Number of closed positions in memory.
    pub fn closed_count(&self) -> usize {
        self.closed.len()
    }

    /// Restore a position from exchange API data (e.g. on startup sync).
    pub fn set_from_api(&mut self, side: Side, qty: Qty, entry_price: Price, last_price: Price) {
        if qty <= 0.0 {
            self.current = None;
            return;
        }
        let now = Instant::now();
        self.current = Some(Position {
            symbol: self.symbol.clone(),
            side,
            qty,
            entry_price,
            last_price,
            opened_at: now,
            updated_at: now,
            fees: 0.0,
            fill_count: 1,
            opened_at_secs: now_secs(),
        });
    }

    /// Clear any open position — used when an externally-closed position is
    /// detected during periodic sync.
    pub fn clear_position(&mut self) {
        self.current = None;
    }
}

/// A position that has been fully closed.
#[derive(Debug, Clone)]
pub struct ClosedPosition {
    pub symbol: Symbol,
    pub side: Side,
    pub qty: Qty,
    pub entry_price: Price,
    pub exit_price: Price,
    pub pnl: Price,
    pub fees: Qty,
    pub opened_at: Instant,
    pub closed_at: Instant,
    pub is_win: Option<bool>,
}

impl ClosedPosition {
    /// Create a closed position from an open one.
    pub fn from_position(pos: &Position, exit_price: Price, extra_fee: Qty) -> Self {
        let total_fee = pos.fees + extra_fee;
        let pnl = match pos.side {
            Side::Buy => (exit_price - pos.entry_price) * pos.qty - total_fee,
            Side::Sell => (pos.entry_price - exit_price) * pos.qty - total_fee,
        };
        Self {
            symbol: pos.symbol.clone(),
            side: pos.side,
            qty: pos.qty,
            entry_price: pos.entry_price,
            exit_price,
            pnl,
            fees: total_fee,
            opened_at: pos.opened_at,
            closed_at: Instant::now(),
            is_win: Some(pnl > 0.0),
        }
    }
}
