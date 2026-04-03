//! # `engine/emitter.rs`
//!
//! The **Emitter** is the signal-generation stage of the trading engine.
//! It receives parsed flow state from the [`Parser`] and evaluates the
//! entry and exit conditions for the liquidity-walking strategy.
//!
//! ## Signal generation loop
//!
//! ```text
//!  Parser (state) ──▶  [Emitter]
//!                        ├─ entry_condition_met()?
//!                        │   └─ dominant flow + thin passive book
//!                        ├─ exit_condition_met()?
//!                        │   └─ thickening / momentum loss
//!                        └─ emit StrategySignal ──▶ Executor
//! ```
//!
//! ## Entry conditions (all must be true)
//!
//! 1. **Dominant flow detected** — a rolling window shows persistent
//!    aggressive pressure on one side (`|net_imbalance| ≥ threshold`).
//!
//! 2. **Thin passive book** — the opposing side's top-N levels contain
//!    less than `BOOK_THIN_THRESHOLD` total quantity.  The aggressive
//!    flow can consume this wall quickly.
//!
//! 3. **Order-size safety** — our hypothetical order size `Q` would not
//!    instantly devour the thin liquidity and cause adverse slippage:
//!    `Q < BOOK_THIN_THRESHOLD * ENTRY_SIZE_RATIO`.
//!
//! ## Exit conditions (any triggers exit)
//!
//! 1. **Liquidity thickening** — the passive side's quantity rises above
//!    `BOOK_THICK_THRESHOLD`, indicating the market is absorbing or
//!    reversing.
//!
//! 2. **Momentum loss** — the dominant window's `net_imbalance` drops
//!    below `DOMINANCE_THRESHOLD`, or the opposing side becomes dominant.
//!
//! 3. **Opposing side takes over** — a shorter window shows the other
//!    side now has dominance.
//!
//! ## Output granularity
//!
//! The emitter records burst windows at 5 s, 10 s, 20 s, 30 s, 50 s,
//! and 360 s granularity.  These are the inputs used for both entry
//! and exit decisions:
//!
//! - Short windows (5–20 s): entry triggers and fast exit signals
//! - Medium windows (30–50 s): confirmation of persistence
//! - Long windows (360 s): trend context and stale-signal filtering
//!
//! ## Future: ML for exits
//!
//! The current exit conditions are rule-based.  Future work may add an
//! ML model (e.g. a lightweight online classifier) that learns optimal
//! exit timing from historical signals and P&L data.

use crate::engine::parser::{ParsedState, WindowStats};
use crate::engine::types::{ExitReason, SignalType, StrategySignal};
use crate::provider::providertypes::{Price, Qty, Side, Symbol};

/// Default number of book levels to inspect for liquidity thinness.
pub const DEFAULT_LIQUIDITY_LEVELS: usize = 20;

/// Threshold for calling a book "thin" (base qty in top N levels).
///
/// If the passive side has less than this quantity across the top
/// `LIQUIDITY_LEVELS` levels, it is considered thin enough for entry.
pub const DEFAULT_BOOK_THIN_THRESHOLD: Qty = 0.5;

/// Threshold for calling a book "thick" (triggers exit).
///
/// If the passive side rises above this quantity, the trade is exited.
pub const DEFAULT_BOOK_THICK_THRESHOLD: Qty = 5.0;

/// Fraction of the thin-book threshold our order size should not exceed.
///
/// Prevents our order from being the one that consumes the thin wall.
pub const DEFAULT_ENTRY_SIZE_RATIO: f64 = 0.25;

/// Minimum notional value (quote) to consider trading.
///
/// Filters out micro-liquidty events on penny-tick instruments.
pub const DEFAULT_MIN_NOTIONAL: f64 = 10.0;

/// Default warm-up trades before the emitter can signal.
///
/// Gives the flow windows time to accumulate meaningful data.
pub const DEFAULT_WARMUP_TRADES: usize = 5;
pub const DEFAULT_WARMUP_SECONDS: usize = 20;
pub const DEFAULT_MIN_HOLD_SECS: usize = 60;

/// Emitter configuration.  All fields are tunable at runtime.
#[derive(Debug, Clone)]
pub struct EmitterConfig {
    /// Number of book levels to inspect for liquidity thinness.  Default: 20.
    pub liquidity_levels: usize,

    /// Book thin threshold (base qty).  Default: 0.5.
    pub book_thin_threshold: Qty,

    /// Book thick threshold (base qty).  Default: 5.0.
    pub book_thick_threshold: Qty,

    /// Max fraction of thin-book qty our order can be.  Default: 0.25.
    pub entry_size_ratio: f64,

    /// Min notional (price × qty) to consider a trade.  Default: $10.
    pub min_notional: f64,

    /// Trades to wait before emitting first signal.  Default: 5.
    pub warmup_trades: usize,

    /// Seconds to wait before emitting first signal.  Default: 20.
    pub warmup_seconds: usize,

    /// Min seconds to hold a position before exit conditions can fire.  Default: 60.
    pub min_hold_secs: usize,

    /// Symbol this emitter is configured for.
    pub symbol: Symbol,

    /// Exchange this emitter is configured for.
    pub exchange: crate::provider::providertypes::Exchange,
}

impl Default for EmitterConfig {
    fn default() -> Self {
        Self {
            liquidity_levels: DEFAULT_LIQUIDITY_LEVELS,
            book_thin_threshold: DEFAULT_BOOK_THIN_THRESHOLD,
            book_thick_threshold: DEFAULT_BOOK_THICK_THRESHOLD,
            entry_size_ratio: DEFAULT_ENTRY_SIZE_RATIO,
            min_notional: DEFAULT_MIN_NOTIONAL,
            warmup_trades: DEFAULT_WARMUP_TRADES,
            warmup_seconds: DEFAULT_WARMUP_SECONDS,
            min_hold_secs: DEFAULT_MIN_HOLD_SECS,
            symbol: Symbol::from("BTCUSDT"),
            exchange: crate::provider::providertypes::Exchange::Bybit,
        }
    }
}

/// Position tracking for exit condition evaluation.
#[derive(Debug, Clone)]
pub struct Position {
    pub side: Side,
    pub entry_price: Price,
    pub quantity: Qty,
    pub opened_at: std::time::Instant,
}

impl Position {
    pub fn new(side: Side, entry_price: Price, quantity: Qty) -> Self {
        Self {
            side,
            entry_price,
            quantity,
            opened_at: std::time::Instant::now(),
        }
    }
}

/// The emitter state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitterState {
    /// No position open, waiting for entry conditions.
    Idle,

    /// Position is open, monitoring exit conditions.
    InPosition,

    /// Signal emitted but not yet acknowledged by executor.
    SignalPending,
}

impl Default for EmitterState {
    fn default() -> Self {
        Self::Idle
    }
}

/// The signal emitter that evaluates entry/exit conditions.
///
/// ## Usage
///
/// ```rust,ignore
/// let emitter_config = EmitterConfig::default();
/// let parser_config = ParserConfig::default();
/// let mut emitter = SignalEmitter::new(emitter_config, parser_config);
///
/// let mut parser = FlowParser::new(parser_config);
/// let mut executor_tx = /* ... */;
///
/// loop {
///     let output = rx.recv().await?;
///     parser.update(&output);
///
///     if let Some(signal) = emitter.evaluate(&parser.state()) {
///         executor_tx.send(signal).await?;
///     }
/// }
/// ```
pub struct SignalEmitter {
    config: EmitterConfig,
    state: EmitterState,
    position: Option<Position>,
    warmup_counter: usize,
    started_at: std::time::Instant,
}

impl SignalEmitter {
    /// Create a new emitter with the given configuration.
    pub fn new(config: EmitterConfig) -> Self {
        Self {
            config,
            state: EmitterState::Idle,
            position: None,
            warmup_counter: 0,
            started_at: std::time::Instant::now(),
        }
    }

    /// Evaluate the current parsed state and return a signal if conditions are met.
    ///
    /// Returns `Some(StrategySignal)` if the emitter decides to act,
    /// `None` if no action is warranted at this time.
    ///
    /// This method is stateless with respect to the bus — it evaluates
    /// only the current `ParsedState`.  Position state is tracked
    /// internally via `self.position`.
    pub fn evaluate(&mut self, state: &ParsedState) -> Option<StrategySignal> {
        match self.state {
            EmitterState::Idle => self.evaluate_entry(state),
            EmitterState::InPosition => self.evaluate_exit(state),
            EmitterState::SignalPending => None,
        }
    }

    /// Called by the executor to acknowledge a signal.
    ///
    /// Transitions from `SignalPending` to `InPosition` once the order
    /// is submitted, or back to `Idle` if the order was rejected.
    pub fn acknowledge_entry(&mut self, position: Position) {
        if self.state == EmitterState::SignalPending {
            self.position = Some(position);
            self.state = EmitterState::InPosition;
        }
    }

    /// Called by the executor when a position is closed.
    pub fn acknowledge_exit(&mut self) {
        self.position = None;
        self.state = EmitterState::Idle;
        self.warmup_counter = 0;
        self.started_at = std::time::Instant::now();
    }

    /// Manually force an exit (e.g. from a risk system).
    pub fn force_exit(&mut self, reason: ExitReason) -> Option<StrategySignal> {
        if let Some(pos) = &self.position {
            self.state = EmitterState::Idle;
            let signal = StrategySignal {
                signal_type: SignalType::Exit,
                side: pos.side,
                quantity: pos.quantity,
                entry_price: Some(pos.entry_price),
                stop_loss: None,
                take_profit: None,
                confidence: 1.0,
                reason: format!("Force exit: {:?}", reason),
                trigger_window_secs: 0,
                trigger_imbalance: 0.0,
                passive_book_qty: 0.0,
            };
            self.position = None;
            Some(signal)
        } else {
            None
        }
    }

    /// Returns the current emitter state.
    #[inline]
    pub fn state(&self) -> EmitterState {
        self.state
    }

    /// Returns the current position, if any.
    #[inline]
    pub fn position(&self) -> Option<&Position> {
        self.position.as_ref()
    }

    /// Check entry conditions against the current state.
    fn evaluate_entry(&mut self, state: &ParsedState) -> Option<StrategySignal> {
        self.warmup_counter += 1;

        let elapsed_secs = self.started_at.elapsed().as_secs() as usize;
        if self.warmup_counter < self.config.warmup_trades
            || elapsed_secs < self.config.warmup_seconds
        {
            return None;
        }

        let dominant_side = state.primary_signal?;

        let book = state.book.as_ref()?;

        let passive_qty = match dominant_side {
            Side::Buy => book.passive_ask_qty,
            Side::Sell => book.passive_bid_qty,
        };

        if passive_qty >= self.config.book_thin_threshold {
            return None;
        }

        let trigger_window = self.config.liquidity_levels as u64;
        let stats = state.windows.get(&trigger_window)?;

        if !stats.is_dominant(
            crate::engine::parser::DEFAULT_DOMINANCE_THRESHOLD,
            crate::engine::parser::DEFAULT_MIN_TRADES,
            crate::engine::parser::DEFAULT_MIN_WINDOW_QTY,
        ) {
            return None;
        }

        let suggested_qty = self.config.book_thin_threshold * self.config.entry_size_ratio;

        let entry_price = book.mid_price;

        let confidence = self.compute_confidence(state, dominant_side, passive_qty);

        let stop_loss = self.compute_stop_loss(entry_price, dominant_side);
        let take_profit = self.compute_take_profit(entry_price, dominant_side);

        let reason = format!(
            "Entry: {} dominance on {}s window (imbalance={:.2}), passive_qty={:.4} < thin_threshold={:.4}",
            dominant_side.debug_name(),
            stats.duration_secs,
            stats.net_imbalance,
            passive_qty,
            self.config.book_thin_threshold,
        );

        self.state = EmitterState::SignalPending;

        Some(StrategySignal {
            signal_type: SignalType::Entry,
            side: dominant_side,
            quantity: suggested_qty,
            entry_price,
            stop_loss,
            take_profit,
            confidence,
            reason,
            trigger_window_secs: stats.duration_secs,
            trigger_imbalance: stats.net_imbalance,
            passive_book_qty: passive_qty,
        })
    }

    /// Check exit conditions against the current state.
    fn evaluate_exit(&mut self, state: &ParsedState) -> Option<StrategySignal> {
        let position = self.position.as_ref()?;

        let held_secs = position.opened_at.elapsed().as_secs() as usize;
        if held_secs < self.config.min_hold_secs {
            return None;
        }

        let passive_qty = match position.side {
            Side::Buy => state.book.as_ref()?.passive_bid_qty,
            Side::Sell => state.book.as_ref()?.passive_ask_qty,
        };

        if passive_qty >= self.config.book_thick_threshold {
            return self.emit_exit(state, ExitReason::LiquidityThickened);
        }

        let stats = state.windows.values().find(|w| {
            w.duration_secs <= 90
                && w.is_dominant(
                    crate::engine::parser::DEFAULT_DOMINANCE_THRESHOLD,
                    crate::engine::parser::DEFAULT_MIN_TRADES,
                    crate::engine::parser::DEFAULT_MIN_WINDOW_QTY,
                )
        });

        if let Some(s) = stats {
            if s.dominant_side != Some(position.side) {
                return self.emit_exit(state, ExitReason::MomentumLoss);
            }
        } else {
            if state.windows.values().any(|w| w.is_dominant(0.5, 2, 0.001)) {
                return self.emit_exit(state, ExitReason::MomentumLoss);
            }
        }

        if let Some(book) = &state.book {
            if let Some(mid) = book.mid_price {
                let pnl_per_unit = match position.side {
                    Side::Buy => mid - position.entry_price,
                    Side::Sell => position.entry_price - mid,
                };

                let sl = self.config.book_thin_threshold * 0.5;
                if pnl_per_unit.abs() > sl {
                    return self.emit_exit(state, ExitReason::StopLoss);
                }
            }
        }

        None
    }

    fn emit_exit(&mut self, state: &ParsedState, reason: ExitReason) -> Option<StrategySignal> {
        let position = self.position.clone()?;

        self.state = EmitterState::SignalPending;

        Some(StrategySignal {
            signal_type: SignalType::Exit,
            side: position.side,
            quantity: position.quantity,
            entry_price: Some(position.entry_price),
            stop_loss: None,
            take_profit: None,
            confidence: 1.0,
            reason: format!("Exit: {:?}", reason),
            trigger_window_secs: 0,
            trigger_imbalance: 0.0,
            passive_book_qty: 0.0,
        })
    }

    /// Compute a confidence score in [0.0, 1.0] based on:
    /// - Flow dominance magnitude
    /// - Book thinness magnitude
    /// - Number of supporting windows
    fn compute_confidence(
        &self,
        state: &ParsedState,
        dominant_side: Side,
        passive_qty: Qty,
    ) -> f64 {
        let dominant_stats: Vec<&WindowStats> = state
            .windows
            .values()
            .filter(|w| w.dominant_side == Some(dominant_side))
            .collect();

        let count_score = (dominant_stats.len() as f64 / 6.0).min(1.0);

        let avg_imbalance = if dominant_stats.is_empty() {
            0.0
        } else {
            dominant_stats
                .iter()
                .map(|w| w.net_imbalance.abs())
                .sum::<f64>()
                / dominant_stats.len() as f64
        };

        let imbalance_score = avg_imbalance;

        let thinness_score = 1.0 - (passive_qty / self.config.book_thin_threshold).min(1.0);

        (count_score * 0.3 + imbalance_score * 0.4 + thinness_score * 0.3).clamp(0.0, 1.0)
    }

    fn compute_stop_loss(&self, entry_price: Option<Price>, side: Side) -> Option<Price> {
        let ep = entry_price?;
        let sl_distance = ep * 0.005;
        match side {
            Side::Buy => Some(ep - sl_distance),
            Side::Sell => Some(ep + sl_distance),
        }
    }

    fn compute_take_profit(&self, entry_price: Option<Price>, side: Side) -> Option<Price> {
        let ep = entry_price?;
        let tp_distance = ep * 0.015;
        match side {
            Side::Buy => Some(ep + tp_distance),
            Side::Sell => Some(ep - tp_distance),
        }
    }
}

trait DebugSide {
    fn debug_name(&self) -> &'static str;
}

impl DebugSide for Side {
    fn debug_name(&self) -> &'static str {
        match self {
            Side::Buy => "BUY",
            Side::Sell => "SELL",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_entry_requires_thin_book() {
        let config = EmitterConfig {
            book_thin_threshold: 0.5,
            warmup_trades: 1,
            warmup_seconds: 0,
            ..Default::default()
        };
        let mut emitter = SignalEmitter::new(config);

        let mut state = ParsedState::default();
        state.primary_signal = Some(Side::Buy);

        let signal = emitter.evaluate(&state);
        assert!(signal.is_none(), "Should not signal without book data");
    }
}
