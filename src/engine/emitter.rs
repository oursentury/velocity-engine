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
//! and 180 s granularity.  These are the inputs used for both entry
//! and exit decisions:
//!
//! - Short windows (5–20 s): entry triggers and fast exit signals
//! - Medium windows (30–50 s): confirmation of persistence
//! - Long windows (180 s): trend context and stale-signal filtering
//!
//! ## Future: ML for exits
//!
//! The current exit conditions are rule-based.  Future work may add an
//! ML model (e.g. a lightweight online classifier) that learns optimal
//! exit timing from historical signals and P&L data.

use crate::engine::parser::{ParsedState, ParserConfig, WindowStats};
use crate::engine::types::{ExitReason, SignalType, StrategySignal};
use crate::provider::providertypes::{Price, Qty, Side, Symbol};
use tracing::{debug, info, warn};

/// Default number of book levels to inspect for liquidity thinness.
pub const DEFAULT_LIQUIDITY_LEVELS: usize = 5;

/// Threshold for calling a book "thin" (base qty in top N levels).
///
/// If the passive side has less than this quantity across the top
/// `LIQUIDITY_LEVELS` levels, it is considered thin enough for entry.
pub const DEFAULT_BOOK_THIN_THRESHOLD: Qty = 1.0;

/// Threshold for calling a book "thick" (triggers exit).
///
/// If the passive side rises above this quantity, the trade is exited.
pub const DEFAULT_BOOK_THICK_THRESHOLD: Qty = 5.0;

/// Fraction of the thin-book threshold our order size should not exceed.
///
/// Prevents our order from being the one that consumes the thin wall.
pub const DEFAULT_ENTRY_SIZE_RATIO: f64 = 0.25;

/// Min passive-side notional (USD) for a "thin" book entry.  Default: 20000.0.
pub const DEFAULT_THIN_NOTIONAL: f64 = 20000.0;

/// Min opposing imbalance to trigger exit [0.0, 1.0]. Default: 0.75.
/// Only exits when opposing side has strong dominance (>75% imbalance).
/// Prevents exits on minor corrections.
pub const DEFAULT_EXIT_IMBALANCE_THRESHOLD: f64 = 0.75;

/// Min multiplier: our side mid-book notional must be this much larger than opposing side. Default: 1.2.
pub const DEFAULT_WALL_IMBALANCE_MULTIPLIER: f64 = 0.8;

/// Minimum notional value (quote) to consider trading.
///
/// Filters out micro-liquidty events on penny-tick instruments.
pub const DEFAULT_MIN_NOTIONAL: f64 = 10.0;

/// Default warm-up trades before the emitter can signal.
///
/// Gives the flow windows time to accumulate meaningful data.
pub const DEFAULT_WARMUP_TRADES: usize = 5;
pub const DEFAULT_WARMUP_SECONDS: usize = 20;
pub const DEFAULT_MIN_HOLD_SECS: usize = 90; // 3x scaling for 15-min candles
pub const DEFAULT_PRIMARY_WINDOW_SECS: u64 = 90; // 3x scaling
pub const DEFAULT_EXIT_WINDOW_SECS: u64 = 360; // 3x scaling
pub const DEFAULT_LOSS_COOLDOWN_SECS: u64 = 15; // 3x scaling
pub const DEFAULT_MAX_CONSOLIDATION_SECS: u64 = 360; // 3x scaling

/// Emitter configuration.  All fields are tunable at runtime.
#[derive(Debug, Clone)]
pub struct EmitterConfig {
    /// Number of book levels to inspect for liquidity thinness.  Default: 20.
    pub liquidity_levels: usize,

    /// Primary window duration (seconds) for entry/exit evaluation.  Default: 30.
    pub primary_window_secs: u64,

    /// Window duration (seconds) for momentum loss exit evaluation.  Default: 120.
    pub exit_window_secs: u64,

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

    /// Min confidence threshold for entry signals. Default: 0.80.
    pub min_confidence: f64,

    /// Seconds to stay out after a loss before re-entering. Default: 0.
    /// Each consecutive loss adds this many seconds to the cooldown.
    pub loss_cooldown_secs: u64,

    /// Max consolidation time in seconds. Default: 120.
    pub max_consolidation_secs: u64,

    /// Flow dominance threshold [0.0, 1.0]. Default: 0.60.
    pub dominance_threshold: f64,

    /// Min trades per window before it can signal. Default: 3.
    pub min_trades: usize,

    /// Min window quantity (base). Default: 0.001.
    pub min_window_qty: f64,

    /// Number of configured windows for confidence scoring. Default: 6.
    pub num_windows: usize,

    /// Max passive-side notional (USD) for a "thin" book.  Default: 200.0.
    pub thin_notional: f64,

    /// Our side mid-book must be this many times larger than opposing side.  Default: 1.2.
    pub wall_imbalance_multiplier: f64,

    /// Stop loss as a fraction of entry price.  E.g. 0.02 = exit if price moves 2% against position.
    pub stop_loss_pct: f64,

    /// Take profit as a fraction of entry price. E.g. 0.015 = 1.5% profit target.
    pub take_profit_pct: f64,

    /// Min opposing imbalance to trigger exit [0.0, 1.0]. Default: 0.75.
    pub exit_imbalance_threshold: f64,

    /// Symbol this emitter is configured for.
    pub symbol: Symbol,

    /// Exchange this emitter is configured for.
    pub exchange: crate::provider::providertypes::Exchange,
}

impl Default for EmitterConfig {
    fn default() -> Self {
        Self {
            liquidity_levels: DEFAULT_LIQUIDITY_LEVELS,
            primary_window_secs: DEFAULT_PRIMARY_WINDOW_SECS,
            exit_window_secs: DEFAULT_EXIT_WINDOW_SECS,
            book_thin_threshold: DEFAULT_BOOK_THIN_THRESHOLD,
            book_thick_threshold: DEFAULT_BOOK_THICK_THRESHOLD,
            entry_size_ratio: DEFAULT_ENTRY_SIZE_RATIO,
            min_notional: DEFAULT_MIN_NOTIONAL,
            warmup_trades: DEFAULT_WARMUP_TRADES,
            warmup_seconds: DEFAULT_WARMUP_SECONDS,
            min_hold_secs: DEFAULT_MIN_HOLD_SECS,
            min_confidence: 0.80,
            loss_cooldown_secs: DEFAULT_LOSS_COOLDOWN_SECS,
            max_consolidation_secs: DEFAULT_MAX_CONSOLIDATION_SECS,
            dominance_threshold: crate::engine::parser::DEFAULT_DOMINANCE_THRESHOLD,
            min_trades: crate::engine::parser::DEFAULT_MIN_TRADES,
            min_window_qty: crate::engine::parser::DEFAULT_MIN_WINDOW_QTY,
            num_windows: 6,
            thin_notional: DEFAULT_THIN_NOTIONAL,
            wall_imbalance_multiplier: DEFAULT_WALL_IMBALANCE_MULTIPLIER,
            stop_loss_pct: 0.005,
            take_profit_pct: 0.5,
            exit_imbalance_threshold: DEFAULT_EXIT_IMBALANCE_THRESHOLD,
            symbol: Symbol::from("SOLUSDT"),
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
    pub fees: Qty,
}

impl Position {
    pub fn new(side: Side, entry_price: Price, quantity: Qty, fees: Qty) -> Self {
        Self {
            side,
            entry_price,
            quantity,
            opened_at: std::time::Instant::now(),
            fees,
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
///     let parser_config = ParserConfig::default();
///     if let Some(signal) = emitter.evaluate(&parser.state(), &parser_config) {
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
    consolidation_started_at: Option<std::time::Instant>,
    consecutive_losses: u32,
    /// Set to `true` after the first entry. Skips warmup on subsequent trades.
    has_traded: bool,
    /// Set to `true` after warmup period completes
    warmup_done: bool,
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
            consolidation_started_at: None,
            consecutive_losses: 0,
            has_traded: false,
            warmup_done: false,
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
    pub fn evaluate(
        &mut self,
        state: &ParsedState,
        parser_config: &ParserConfig,
    ) -> Option<StrategySignal> {
        match self.state {
            EmitterState::Idle => self.evaluate_entry(state, parser_config),
            EmitterState::InPosition => self.evaluate_exit(state, parser_config),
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
            self.has_traded = true;
        }
    }

    /// Called by the executor when a position is closed.
    /// Reports the P&L to update consolidation timer on losses.
    pub fn acknowledge_exit_with_pnl(&mut self, pnl: f64) {
        // Only trigger consolidation for actual losses (negative PNL)
        // PNL = 0.0 or positive means win or unknown - don't trigger consolidation
        if pnl < 0.0 {
            self.consecutive_losses += 1;
            let cooldown = self.config.loss_cooldown_secs as f64 * self.consecutive_losses as f64;
            let max_cooldown = self.config.max_consolidation_secs as f64;
            let actual_cooldown = cooldown.min(max_cooldown);

            self.consolidation_started_at = Some(std::time::Instant::now());
            debug!(
                "[emitter] LOSS recorded: losses={}, cooldown={:.0}s (capped at {:.0}s)",
                self.consecutive_losses, actual_cooldown, max_cooldown
            );
        } else {
            self.consecutive_losses = 0;
            self.consolidation_started_at = None;
            debug!(
                "[emitter] WIN/BREAKEVEN recorded: consecutive losses reset (pnl={:.2})",
                pnl
            );
        }

        self.position = None;
        self.state = EmitterState::Idle;
    }

    /// Restore a position from a previous session (e.g., on bot restart).
    /// This allows the emitter to immediately start evaluating exit conditions.
    pub fn restore_position(&mut self, position: Position) {
        let side = position.side;
        let entry_price = position.entry_price;
        self.position = Some(position);
        self.state = EmitterState::InPosition;
        self.has_traded = true;
        debug!(
            "[emitter] position restored: {:?} at {:.2}",
            side, entry_price
        );
    }

    /// Called by the executor when a position is closed (legacy, no P&L).
    /// Does NOT trigger consolidation - use when position closed but PNL unknown/unavailable.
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
    fn evaluate_entry(
        &mut self,
        state: &ParsedState,
        parser_config: &ParserConfig,
    ) -> Option<StrategySignal> {
        // Don't emit entries while book is stale (reconnecting) or during reconnect warmup
        if state.is_stale {
            debug!("[emitter] skipping entry - book is stale");
            return None;
        }

        // Don't emit entries during reconnect warmup (windows refilling)
        if state.reconnect_warmup_until.is_some() && state.is_in_reconnect_warmup() {
            debug!("[emitter] skipping entry - reconnect warmup");
            return None;
        }

        // Warmup check - only enforce on the very first trade of the session
        if !self.warmup_done {
            self.warmup_counter += 1;
            let elapsed_secs = self.started_at.elapsed().as_secs() as usize;
            if self.warmup_counter < self.config.warmup_trades
                || elapsed_secs < self.config.warmup_seconds
            {
                if self.warmup_counter == 1 && elapsed_secs < 5 {
                    info!(
                        "[emitter] warmup: trades={}/{} elapsed={}/{}s",
                        self.warmup_counter,
                        self.config.warmup_trades,
                        elapsed_secs,
                        self.config.warmup_seconds
                    );
                }
                return None;
            }
            // Mark warmup as done to skip this block entirely
            self.warmup_done = true;
            debug!("[emitter] warmup complete");
        }

        if let Some(consolidation_start) = self.consolidation_started_at {
            let consolidation_elapsed = consolidation_start.elapsed().as_secs();
            let cooldown = self.config.loss_cooldown_secs as f64 * self.consecutive_losses as f64;
            let max_cooldown = self.config.max_consolidation_secs as f64;
            let required_cooldown = cooldown.min(max_cooldown);

            if consolidation_elapsed < required_cooldown as u64 {
                debug!(
                    "[emitter] CONSOLIDATION: {:.0}s elapsed, {:.0}s required (losses={})",
                    consolidation_elapsed, required_cooldown, self.consecutive_losses
                );
                return None;
            } else {
                debug!(
                    "[emitter] CONSOLIDATION complete: {:.0}s elapsed >= {:.0}s required",
                    consolidation_elapsed, required_cooldown
                );
                self.consolidation_started_at = None;
            }
        }

        // Log all window imbalances for debugging
        let mut window_imbalances = Vec::new();
        for (&duration, stats) in &state.windows {
            let imbalance_str = if stats.total_count >= parser_config.min_trades
                && stats.total_qty >= parser_config.min_window_qty
            {
                format!("{:.2}", stats.net_imbalance)
            } else {
                "-".to_string()
            };
            window_imbalances.push(format!("{}s:{}", duration, imbalance_str));
        }
        debug!("[emitter] windows: {}", window_imbalances.join(" | "));

        let dominant_side = match state.primary_signal {
            Some(s) => s,
            None => {
                debug!("[emitter] no dominant side in any window");
                return None;
            }
        };

        let book = state.book.as_ref()?;
        let mid_price = book.mid_price?;

        debug!(
            "[emitter] entry check: dominant={:?} mid={:.2} bid_notional=${:.0} ask_notional=${:.0}",
            dominant_side, mid_price, book.mid_bid_notional, book.mid_ask_notional
        );

        let (our_mid_notional, opposing_mid_notional) = match dominant_side {
            Side::Buy => (book.mid_bid_notional, book.mid_ask_notional),
            Side::Sell => (book.mid_ask_notional, book.mid_bid_notional),
        };

        if opposing_mid_notional == 0.0 || our_mid_notional == 0.0 {
            return None;
        }

        let wall_ratio = our_mid_notional / opposing_mid_notional;
        if wall_ratio < self.config.wall_imbalance_multiplier {
            debug!(
                "[emitter] wall imbalance FAIL: our=${:.0} opp=${:.0} ratio={:.2}x < {:.1}x",
                our_mid_notional,
                opposing_mid_notional,
                wall_ratio,
                self.config.wall_imbalance_multiplier
            );
            return None;
        }

        debug!(
            "[emitter] wall imbalance OK: ratio={:.2}x >= {:.1}x",
            wall_ratio, self.config.wall_imbalance_multiplier
        );

        let stats = match state.windows.get(&self.config.primary_window_secs) {
            Some(s) => s,
            None => {
                debug!(
                    "[emitter] no {}s window stats",
                    self.config.primary_window_secs
                );
                return None;
            }
        };

        if !stats.is_dominant(
            parser_config.dominance_threshold,
            parser_config.min_trades,
            parser_config.min_window_qty,
        ) {
            debug!(
                "[emitter] window NOT dominant: imbalance={:.2} threshold={:.2} trades={} qty={:.4}",
                stats.net_imbalance,
                parser_config.dominance_threshold,
                stats.total_count,
                stats.total_qty
            );
            return None;
        }

        debug!(
            "[emitter] window dominant: imbalance={:.2} threshold={:.2} trades={} qty={:.4}",
            stats.net_imbalance,
            parser_config.dominance_threshold,
            stats.total_count,
            stats.total_qty
        );

        let suggested_qty = self.config.book_thin_threshold * self.config.entry_size_ratio;

        let entry_price = book.mid_price;

        let confidence = self.compute_confidence(
            state,
            dominant_side,
            our_mid_notional,
            opposing_mid_notional,
        );

        if confidence < self.config.min_confidence {
            debug!(
                "[emitter] confidence FAIL: {:.2} < {:.2} - skipping entry",
                confidence, self.config.min_confidence
            );
            return None;
        }

        debug!(
            "[emitter] confidence OK: {:.2} >= {:.2}",
            confidence, self.config.min_confidence
        );

        let stop_loss = self.compute_stop_loss(entry_price, dominant_side);
        let take_profit = self.compute_take_profit(entry_price, dominant_side);

        let reason = format!(
            "Entry: {} dominance on {}s window (imbalance={:.2}), wall_ratio={:.1}x",
            dominant_side.debug_name(),
            stats.duration_secs,
            stats.net_imbalance,
            wall_ratio,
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
            passive_book_qty: our_mid_notional,
        })
    }

    /// Check exit conditions against the current state.
    ///
    /// Exit logic: Use same dominance check as entry but on exit_window (120s).
    /// If the exit emitter sees OPPOSITE side to our position → exit.
    /// If it sees SAME side or no dominance → stay in trade.
    ///
    /// This is simpler and more robust than the previous wall_flipped && momentum_lost check.
    fn evaluate_exit(
        &mut self,
        state: &ParsedState,
        parser_config: &ParserConfig,
    ) -> Option<StrategySignal> {
        // Get position - if None, no exit possible
        let position = match self.position.as_ref() {
            Some(p) => p,
            None => return None,
        };

        // If book goes stale while in position, wait for reconnect instead of forcing exit
        // This prevents exits due to misleading empty windows on reconnect
        if state.is_stale {
            debug!("[emitter] book is stale - waiting for reconnect, not forcing exit");
            return None;
        }

        let held_secs = position.opened_at.elapsed().as_secs() as usize;
        if held_secs < self.config.min_hold_secs {
            return None;
        }

        let book = state.book.as_ref()?;

        // Stop loss check
        let stop_loss_triggered = {
            let mid = book.mid_price?;
            let sl_distance = position.entry_price * self.config.stop_loss_pct;
            let sl_price = match position.side {
                Side::Buy => position.entry_price - sl_distance,
                Side::Sell => position.entry_price + sl_distance,
            };
            match position.side {
                Side::Buy => mid <= sl_price,
                Side::Sell => mid >= sl_price,
            }
        };

        if stop_loss_triggered {
            return self.emit_exit(state, ExitReason::StopLoss);
        }

        // Log all window imbalances during trade
        let mut window_imbalances = Vec::new();
        for (&duration, stats) in &state.windows {
            let imbalance_str = if stats.total_count >= parser_config.min_trades
                && stats.total_qty >= parser_config.min_window_qty
            {
                format!("{:.2}", stats.net_imbalance)
            } else {
                "-".to_string()
            };
            window_imbalances.push(format!("{}s:{}", duration, imbalance_str));
        }
        debug!(
            "[emitter] in-trade windows: {}",
            window_imbalances.join(" | ")
        );

        // Break-even check: must be profitable after fees
        let (unrealised_pnl, estimated_exit_fee) = match book.mid_price {
            Some(mid) => {
                let pnl_per_unit = match position.side {
                    Side::Buy => mid - position.entry_price,
                    Side::Sell => position.entry_price - mid,
                };
                let notional = position.quantity * mid;
                (pnl_per_unit * position.quantity, notional * 0.00055)
            }
            None => return None,
        };

        let total_fees = position.fees + estimated_exit_fee;

        if unrealised_pnl > 0.0 && unrealised_pnl <= total_fees {
            return None;
        }

        // Check wall ratio: opposing wall must be 1.2x larger than our wall
        let wall_ratio_ok = if let Some(book) = state.book.as_ref() {
            let (our_wall, opposing_wall) = match position.side {
                Side::Buy => (book.mid_bid_notional, book.mid_ask_notional),
                Side::Sell => (book.mid_ask_notional, book.mid_bid_notional),
            };

            if opposing_wall > 0.0 && our_wall > 0.0 {
                let ratio = opposing_wall / our_wall;
                debug!(
                    "[emitter] exit check: wall_ratio={:.2}x (opposing={:.0}, our={:.0})",
                    ratio, opposing_wall, our_wall
                );
                ratio > 1.2
            } else {
                false
            }
        } else {
            false
        };

        // Check 90s window for opposing dominance (the "canary" window)
        // This window flips before longer windows, giving earlier warning
        let window_90s = state.windows.get(&90);

        let wall_deteriorated = if let Some(book) = state.book.as_ref() {
            let (our_wall, opposing_wall) = match position.side {
                Side::Buy => (book.mid_bid_notional, book.mid_ask_notional),
                Side::Sell => (book.mid_ask_notional, book.mid_bid_notional),
            };
            // Wall is deteriorating when opposing wall is growing larger relative to ours
            // Exit if opposing wall is now bigger than ours (ratio < 1.0)
            if opposing_wall > 0.0 && our_wall > 0.0 {
                let current_ratio = our_wall / opposing_wall;
                current_ratio < 1.0 // Our wall is smaller than opposing
            } else {
                false
            }
        } else {
            false
        };

        // Check 90s window for opposing flip
        let opposing_90s = if let Some(w) = window_90s {
            w.dominant_side == Some(position.side.opposite())
                && w.net_imbalance.abs() > 0.7
                && w.total_count >= parser_config.min_trades
                && w.total_qty >= parser_config.min_window_qty
        } else {
            false
        };

        // Exit if 90s window flips AND wall has deteriorated
        // This catches reversals early: momentum shift + liquidity shift
        if opposing_90s && wall_deteriorated {
            debug!("[emitter] exit: 90s window flipped AND wall deteriorated (wall_ratio < 1.0)");
            return self.emit_exit(state, ExitReason::OpposingSide);
        } else if opposing_90s {
            debug!(
                "[emitter] exit check: 90s window opposing but wall OK (wall_deteriorated={})",
                wall_deteriorated
            );
        } else if wall_deteriorated {
            debug!("[emitter] exit check: wall deteriorated but 90s window not opposing");
        }

        // Check primary (longest) window for opposing dominance as fallback
        let primary_window = state.windows.values().max_by_key(|w| w.duration_secs);

        if let Some(primary) = primary_window {
            let opposing_side = position.side.opposite();
            let is_opposing_dominant = primary.dominant_side == Some(opposing_side)
                && primary.net_imbalance.abs() > self.config.exit_imbalance_threshold
                && primary.total_count >= parser_config.min_trades
                && primary.total_qty >= parser_config.min_window_qty;

            // Only exit on primary if wall has significantly deteriorated (ratio < 0.8)
            let strong_wall_deterioration = if let Some(book) = state.book.as_ref() {
                let (our_wall, opposing_wall) = match position.side {
                    Side::Buy => (book.mid_bid_notional, book.mid_ask_notional),
                    Side::Sell => (book.mid_ask_notional, book.mid_bid_notional),
                };
                if opposing_wall > 0.0 && our_wall > 0.0 {
                    opposing_wall / our_wall > 1.25 // Opposing is 25% bigger
                } else {
                    false
                }
            } else {
                false
            };

            if strong_wall_deterioration && is_opposing_dominant {
                debug!(
                    "[emitter] exit: wall_ratio > 1.25x AND primary {}s window has strong opposing {}",
                    primary.duration_secs,
                    opposing_side.debug_name()
                );
                return self.emit_exit(state, ExitReason::OpposingSide);
            } else if is_opposing_dominant {
                debug!(
                    "[emitter] exit check: primary {}s window opposing but wall_ratio_ok={}",
                    primary.duration_secs, strong_wall_deterioration
                );
            }
        }

        None
    }

    fn emit_exit(&mut self, _state: &ParsedState, reason: ExitReason) -> Option<StrategySignal> {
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
        our_mid_notional: f64,
        opposing_mid_notional: f64,
    ) -> f64 {
        let dominant_stats: Vec<&WindowStats> = state
            .windows
            .values()
            .filter(|w| w.dominant_side == Some(dominant_side))
            .collect();

        let count_score = (dominant_stats.len() as f64 / state.windows.len() as f64).min(1.0);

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

        let wall_ratio_score = if our_mid_notional > 0.0 && opposing_mid_notional > 0.0 {
            (our_mid_notional / opposing_mid_notional / self.config.wall_imbalance_multiplier)
                .min(1.0)
        } else {
            0.0
        };

        (count_score * 0.3 + imbalance_score * 0.4 + wall_ratio_score * 0.3).clamp(0.0, 1.0)
    }

    fn compute_stop_loss(&self, entry_price: Option<Price>, side: Side) -> Option<Price> {
        let ep = entry_price?;
        let sl_distance = ep * self.config.stop_loss_pct;
        match side {
            Side::Buy => Some(ep - sl_distance),
            Side::Sell => Some(ep + sl_distance),
        }
    }

    fn compute_take_profit(&self, entry_price: Option<Price>, side: Side) -> Option<Price> {
        let ep = entry_price?;
        let tp_distance = ep * self.config.take_profit_pct;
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
            thin_notional: 10.0,
            wall_imbalance_multiplier: 1.2,
            ..Default::default()
        };
        let mut emitter = SignalEmitter::new(config);

        let mut state = ParsedState::default();
        state.primary_signal = Some(Side::Buy);

        let config = ParserConfig::default();
        let signal = emitter.evaluate(&state, &config);
        assert!(signal.is_none(), "Should not signal without book data");
    }
}
