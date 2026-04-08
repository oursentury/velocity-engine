//! # `engine/parser.rs`
//!
//! The **Parser** is the first stage of the trading engine.  Its job is to
//! compile raw [`ProviderOutput`] events from the data provider into a
//! structured, time-windowed view of aggressive flow that the [`Emitter`] can
//! consume to generate trade signals.
//!
//! ## Architecture
//!
//! ```text
//!  ProviderOutput (from broadcast bus)
//!       │  Trade + BookSummary
//!       ▼
//!  [Parser]
//!    ├─ Updates FlowWindows at multiple granularities
//!    ├─ Tracks directional pressure (buy/sell imbalance)
//!    ├─ Computes flow dominance ratios per window
//!    └─ Exposes parsed state to the Emitter
//!       ▼
//!  [Emitter]
//!    ├─ Checks entry conditions (dominance + thin liquidity)
//!    ├─ Monitors exit conditions (thickening / momentum loss)
//!    └─ Emits StrategySignal to the Executor
//!       ▼
//!  [Executor] (future)
//! ```
//!
//! ## Flow window concept
//!
//! The parser maintains a rolling window of trades for each of several
//! durations (5 s, 10 s, 20 s, 30 s, 50 s, 120 s by default).  For each
//! window it computes:
//!
//! | Metric                    | Description                                              |
//! |---------------------------|----------------------------------------------------------|
//! | `total_buy_qty`           | Sum of quantities on aggressive buy trades              |
//! | `total_sell_qty`          | Sum of quantities on aggressive sell trades             |
//! | `buy_count`               | Number of buy trades                                    |
//! | `sell_count`              | Number of sell trades                                   |
//! | `net_imbalance`           | `(buy_qty − sell_qty) / (buy_qty + sell_qty)` ∈ [−1, 1] |
//! | `dominant_side`           | `Buy` if `net_imbalance > 0`, `Sell` if `< 0`, `None` if balanced |
//!
//! A window with `|net_imbalance| ≥ DOMINANCE_THRESHOLD` (default 0.60) is
//! considered a **persistent directional burst**.  The emitter uses the
//! shortest window that shows dominance as the entry trigger.
//!
//! ## Required Cargo dependencies
//!
//! ```toml
//! [dependencies]
//! tokio = { version = "1", features = ["full"] }
//! ```

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::provider::providerengine::{BookSummary, ProviderOutput};
use crate::provider::providertypes::{Price, Qty, Side, Symbol, Trade};

/// Default burst-window durations the parser tracks.
///
/// These are the short recent windows mentioned in the strategy spec.
/// The output at each interval is used as inputs for entry/exit decisions.
pub const DEFAULT_WINDOW_DURATIONS: &[u64] = &[5, 10, 20, 30, 60, 120];

/// Default threshold for calling a window "dominant".
///
/// A window is dominant when `|net_imbalance| ≥ DOMINANCE_THRESHOLD`.
/// Range: 0.0 (no threshold) to 1.0 (only pure one-sided flow counts).
pub const DEFAULT_DOMINANCE_THRESHOLD: f64 = 0.60;

/// Default minimum trade count in a window before it can signal.
///
/// Prevents a single large trade from triggering on a tiny window.
pub const DEFAULT_MIN_TRADES: usize = 3;

/// Default minimum total quantity in a window (base currency).
///
/// Prevents tiny-quantity wash trades from triggering.
pub const DEFAULT_MIN_WINDOW_QTY: Qty = 0.001;

/// Configuration for the parser's strategy parameters.
///
/// All fields are public so callers can tune without touching source.
#[derive(Debug, Clone)]
pub struct ParserConfig {
    /// Window durations in **seconds** to track.  Default: [5, 10, 20, 30, 50, 120].
    pub window_durations: Vec<u64>,

    /// Flow dominance threshold [0.0, 1.0].  Default: 0.60.
    ///
    /// Window is dominant when `|net_imbalance| ≥ threshold`.
    pub dominance_threshold: f64,

    /// Minimum number of trades in a window before it can signal.  Default: 3.
    pub min_trades: usize,

    /// Minimum total qty (base) in a window.  Default: 0.001.
    pub min_window_qty: Qty,

    /// Symbol this parser instance tracks.  Used for logging and filtering.
    pub symbol: Symbol,

    /// Exchange this parser instance tracks.
    pub exchange: crate::provider::providertypes::Exchange,
}

impl Default for ParserConfig {
    fn default() -> Self {
        Self {
            window_durations: DEFAULT_WINDOW_DURATIONS.to_vec(),
            dominance_threshold: DEFAULT_DOMINANCE_THRESHOLD,
            min_trades: DEFAULT_MIN_TRADES,
            min_window_qty: DEFAULT_MIN_WINDOW_QTY,
            symbol: Symbol::from("SOLUSDT"),
            exchange: crate::provider::providertypes::Exchange::Bybit,
        }
    }
}

/// A rolling trade log entry with all fields needed for window computation.
#[derive(Debug, Clone)]
pub struct TradeEntry {
    ts: Instant,
    qty: Qty,
    side: Side,
    price: Price,
    trade_id: String,
}

/// Statistics for one time window.
#[derive(Debug, Clone, Default)]
pub struct WindowStats {
    /// Duration of this window in seconds.
    pub duration_secs: u64,

    /// Sum of quantities for buy (aggressor) trades.
    pub buy_qty: Qty,

    /// Sum of quantities for sell (aggressor) trades.
    pub sell_qty: Qty,

    /// Number of buy trades.
    pub buy_count: usize,

    /// Number of sell trades.
    pub sell_count: usize,

    /// Total number of trades.
    pub total_count: usize,

    /// Total base quantity.
    pub total_qty: Qty,

    /// Net flow imbalance in [−1, 1]:
    /// `(buy_qty − sell_qty) / (buy_qty + sell_qty)`.
    pub net_imbalance: f64,

    /// Dominant side if `|net_imbalance| ≥ threshold`; `None` if balanced.
    pub dominant_side: Option<Side>,
}

impl WindowStats {
    /// Returns `true` if this window has enough conviction to be considered
    /// a persistent directional burst.
    ///
    /// Requires:
    /// - At least `min_trades` total trades.
    /// - At least `min_qty` total quantity.
    /// - `|net_imbalance| ≥ threshold`.
    pub fn is_dominant(&self, threshold: f64, min_trades: usize, min_qty: Qty) -> bool {
        self.total_count >= min_trades
            && self.total_qty >= min_qty
            && self.dominant_side.is_some()
            && self.net_imbalance.abs() >= threshold
    }
}

/// The complete parsed state for one symbol, updated on every trade.
#[derive(Debug, Clone)]
pub struct ParsedState {
    /// Symbol this state belongs to.
    pub symbol: Symbol,

    /// Book summary at the time of the last update (for liquidity checks).
    pub book: Option<BookSummary>,

    /// Whether the book is stale (feed disconnected/reconnecting).
    pub is_stale: bool,

    /// Time until which reconnect warmup is active (windows refilling).
    pub reconnect_warmup_until: Option<Instant>,

    /// Stats for each tracked window duration, keyed by duration in seconds.
    pub windows: std::collections::HashMap<u64, WindowStats>,

    /// The dominant side across the shortest dominant window, if any.
    ///
    /// Used by the emitter as the primary entry trigger.
    pub primary_signal: Option<Side>,

    /// Timestamp of the most recent trade processed.
    pub last_trade_ts: Option<Instant>,

    /// Timestamp when this state was last updated.
    pub updated_at: Instant,
}

impl Default for ParsedState {
    fn default() -> Self {
        Self {
            symbol: Symbol::from("UNKNOWN"),
            book: None,
            is_stale: false,
            reconnect_warmup_until: None,
            windows: std::collections::HashMap::new(),
            primary_signal: None,
            last_trade_ts: None,
            updated_at: Instant::now(),
        }
    }
}

impl ParsedState {
    /// Check if currently in reconnect warmup period.
    pub fn is_in_reconnect_warmup(&self) -> bool {
        if let Some(until) = self.reconnect_warmup_until {
            Instant::now() < until
        } else {
            false
        }
    }
}

/// The core parser that accumulates trades into rolling flow windows.
///
/// ## Usage
///
/// ```rust,ignore
/// let config = ParserConfig::default();
/// let mut parser = FlowParser::new(config);
///
/// loop {
///     let output = rx.recv().await?;
///     parser.update(&output);
///     let state = parser.state();  // consumed by the Emitter
/// }
/// ```
pub struct FlowParser {
    config: ParserConfig,
    state: ParsedState,
    trade_log: VecDeque<TradeEntry>,
}

impl FlowParser {
    /// Create a new parser for `symbol` with the given config.
    pub fn new(config: ParserConfig) -> Self {
        let symbol = config.symbol.clone();
        Self {
            config,
            state: ParsedState {
                symbol,
                ..Default::default()
            },
            trade_log: VecDeque::with_capacity(10_000),
        }
    }

    /// Process a single [`ProviderOutput`] event.
    ///
    /// For trade events, the trade is added to the rolling log and all
    /// window statistics are recomputed.  Book snapshots/deltas update the
    /// cached [`BookSummary`] so the emitter can inspect liquidity.
    ///
    /// This method is idempotent with respect to non-trade events — calling
    /// it multiple times with the same book update will not duplicate work.
    pub fn update(&mut self, output: &ProviderOutput) {
        self.state.book = output.book.clone();
        match &output.event {
            crate::provider::providertypes::MarketEvent::Trade(trade) => {
                self.ingest_trade(trade);
            }
            _ => {}
        }
        self.state.updated_at = Instant::now();
    }

    /// Ingest a single trade into the flow window.
    fn ingest_trade(&mut self, trade: &Trade) {
        let entry = TradeEntry {
            ts: Instant::now(),
            qty: trade.qty,
            side: trade.side,
            price: trade.price,
            trade_id: trade.trade_id.clone(),
        };

        self.trade_log.push_back(entry);
        self.state.last_trade_ts = Some(Instant::now());

        self.recompute_windows();
    }

    /// Remove trades older than the longest window and recompute all stats.
    fn recompute_windows(&mut self) {
        let longest_window = *self.config.window_durations.iter().max().unwrap_or(&120);
        let cutoff = Instant::now() - Duration::from_secs(longest_window);

        while let Some(oldest) = self.trade_log.front() {
            if oldest.ts < cutoff {
                self.trade_log.pop_front();
            } else {
                break;
            }
        }

        self.state.windows.clear();
        let now = Instant::now();

        for &duration in &self.config.window_durations {
            let window_cutoff = now - Duration::from_secs(duration);

            let trades_in_window: Vec<&TradeEntry> = self
                .trade_log
                .iter()
                .filter(|t| t.ts >= window_cutoff)
                .collect();

            let mut stats = WindowStats {
                duration_secs: duration,
                ..Default::default()
            };

            for t in &trades_in_window {
                match t.side {
                    Side::Buy => {
                        stats.buy_qty += t.qty;
                        stats.buy_count += 1;
                    }
                    Side::Sell => {
                        stats.sell_qty += t.qty;
                        stats.sell_count += 1;
                    }
                }
            }

            stats.total_count = stats.buy_count + stats.sell_count;
            stats.total_qty = stats.buy_qty + stats.sell_qty;

            if stats.total_qty > 0.0 {
                stats.net_imbalance = (stats.buy_qty - stats.sell_qty) / stats.total_qty;
            } else {
                stats.net_imbalance = 0.0;
            }

            if stats.net_imbalance > 0.0 {
                stats.dominant_side = Some(Side::Buy);
            } else if stats.net_imbalance < 0.0 {
                stats.dominant_side = Some(Side::Sell);
            }

            self.state.windows.insert(duration, stats);
        }

        self.state.primary_signal = self.derive_primary_signal();
    }

    /// Derive the primary signal from the shortest dominant window.
    ///
    /// The strategy uses the **shortest** window that meets dominance
    /// criteria as the entry trigger.  Shorter windows capture the most
    /// recent burst; longer windows confirm persistence.
    fn derive_primary_signal(&self) -> Option<Side> {
        let mut dominant_windows: Vec<&WindowStats> = self
            .state
            .windows
            .values()
            .filter(|w| {
                w.is_dominant(
                    self.config.dominance_threshold,
                    self.config.min_trades,
                    self.config.min_window_qty,
                )
            })
            .collect();

        dominant_windows.sort_by_key(|w| w.duration_secs);

        dominant_windows.first().and_then(|w| w.dominant_side)
    }

    /// Returns a reference to the current parsed state.
    ///
    /// The emitter reads this to evaluate entry and exit conditions.
    #[inline]
    pub fn state(&self) -> &ParsedState {
        &self.state
    }

    /// Mark the state as stale (feed disconnected).
    /// Does NOT clear windows - keeps trade history to avoid misleading imbalance on reconnect.
    #[inline]
    pub fn mark_stale(&mut self) {
        self.state.is_stale = true;
        self.state.primary_signal = None;
    }

    /// Mark the state as fresh (snapshot received after reconnect).
    /// Starts reconnect warmup period to allow windows to refill.
    #[inline]
    pub fn mark_fresh(&mut self) {
        self.state.is_stale = false;
        self.state.reconnect_warmup_until = Some(
            Instant::now()
                + Duration::from_secs(*self.config.window_durations.iter().max().unwrap_or(&120)),
        );
    }

    /// Check if state is stale.
    #[inline]
    pub fn is_stale(&self) -> bool {
        self.state.is_stale
    }

    /// Returns the config.
    #[inline]
    pub fn config(&self) -> &ParserConfig {
        &self.config
    }

    /// Returns the window stats for a given duration, if tracked.
    #[inline]
    pub fn window_stats(&self, duration_secs: u64) -> Option<&WindowStats> {
        self.state.windows.get(&duration_secs)
    }

    /// Returns the current primary signal side.
    ///
    /// This is a convenience wrapper around `state().primary_signal`.
    #[inline]
    pub fn primary_signal(&self) -> Option<Side> {
        self.state.primary_signal
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn make_trade(qty: f64, side: Side) -> Trade {
        Trade {
            exchange: crate::provider::providertypes::Exchange::Bybit,
            symbol: Symbol::from("BTCUSDT"),
            ts: 0,
            price: 65_000.0,
            qty,
            side,
            trade_id: "test".to_string(),
            is_block_trade: false,
        }
    }

    fn make_output(trade: Trade) -> Arc<ProviderOutput> {
        Arc::new(ProviderOutput {
            event: crate::provider::providertypes::MarketEvent::Trade(trade),
            book: None,
            received_at: Instant::now(),
        })
    }

    #[test]
    fn test_buy_dominance() {
        let config = ParserConfig {
            window_durations: vec![15, 30],
            dominance_threshold: 0.6,
            min_trades: 2,
            min_window_qty: 0.001,
            symbol: Symbol::from("BTCUSDT"),
            exchange: crate::provider::providertypes::Exchange::Bybit,
        };
        let mut parser = FlowParser::new(config);

        for _ in 0..5 {
            parser.update(&make_output(make_trade(1.0, Side::Buy)));
        }

        let stats = parser.window_stats(15).unwrap();
        assert_eq!(stats.buy_count, 5);
        assert_eq!(stats.sell_count, 0);
        assert!(stats.net_imbalance > 0.0);
        assert_eq!(stats.dominant_side, Some(Side::Buy));
        assert_eq!(parser.primary_signal(), Some(Side::Buy));
    }

    #[test]
    fn test_balanced_flow_no_signal() {
        let config = ParserConfig {
            window_durations: vec![15],
            dominance_threshold: 0.6,
            min_trades: 2,
            min_window_qty: 0.001,
            symbol: Symbol::from("BTCUSDT"),
            exchange: crate::provider::providertypes::Exchange::Bybit,
        };
        let mut parser = FlowParser::new(config);

        for i in 0..6 {
            let side = if i % 2 == 0 { Side::Buy } else { Side::Sell };
            parser.update(&make_output(make_trade(1.0, side)));
        }

        let stats = parser.window_stats(15).unwrap();
        assert_eq!(stats.buy_count, 3);
        assert_eq!(stats.sell_count, 3);
        assert!((stats.net_imbalance).abs() < 0.6);
        assert_eq!(parser.primary_signal(), None);
    }
}
