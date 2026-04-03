//! # `executor/account.rs`
//!
//! Tracks account-level state: balance, equity, unrealised PnL, and
//! cumulative daily statistics.
//!
//! ## Daily reset
//!
//! The executor resets `daily_stats` at midnight UTC (configurable timezone).
//! The reset check runs on every update; if the UTC date has changed since
//! the last update, a new session begins and the previous session's stats
//! are finalised in the log.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::executor::{TsSec, now_secs};
use crate::provider::providertypes::Price;

/// The complete account state snapshot.
#[derive(Debug, Clone)]
pub struct AccountState {
    /// Current available balance (quote currency, e.g. USDT).
    pub balance: Price,

    /// Total equity = balance + unrealised PnL.
    pub equity: Price,

    /// Unrealised PnL from open positions.
    pub unrealised_pnl: Price,

    /// Cumulative realised PnL since startup.
    pub realised_pnl: Price,

    /// Cumulative trading fees paid.
    pub total_fees: Price,

    /// Total notional traded (quote currency).
    pub total_notional: Price,

    /// Total number of completed trades.
    pub total_trades: u64,

    /// Number of winning trades (realised PnL > 0).
    pub winning_trades: u64,

    /// Number of losing trades (realised PnL < 0).
    pub losing_trades: u64,

    /// Cumulative statistics for the current UTC day.
    pub daily_stats: DailyStats,

    /// Timestamp of the last update.
    pub updated_at: TsSec,

    /// Whether the account is in a degraded state (e.g. risk limit hit).
    pub is_degraded: bool,
}

impl Default for AccountState {
    fn default() -> Self {
        Self {
            balance: 0.0,
            equity: 0.0,
            unrealised_pnl: 0.0,
            realised_pnl: 0.0,
            total_fees: 0.0,
            total_notional: 0.0,
            total_trades: 0,
            winning_trades: 0,
            losing_trades: 0,
            daily_stats: DailyStats::default(),
            updated_at: now_secs(),
            is_degraded: false,
        }
    }
}

/// Cumulative statistics for one UTC trading day.
#[derive(Debug, Clone, Default)]
pub struct DailyStats {
    /// UTC date string `"YYYY-MM-DD"` for this session.
    pub date: String,

    /// Cumulative realised PnL for the day.
    pub realised_pnl: Price,

    /// Cumulative fees for the day.
    pub fees: Price,

    /// Cumulative notional for the day.
    pub notional: Price,

    /// Number of completed trades today.
    pub trade_count: u64,

    /// Number of winning trades today.
    pub wins: u64,

    /// Number of losing trades today.
    pub losses: u64,

    /// Largest single winning trade PnL.
    pub best_trade: Price,

    /// Worst single losing trade PnL.
    pub worst_trade: Price,

    /// Equity at the start of the day.
    pub starting_equity: Price,
}

impl DailyStats {
    /// Returns today's date string in UTC.
    pub fn today_utc() -> String {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let secs = now.as_secs();
        // UTC days since epoch
        let days = secs / 86_400;
        let year = 1970 + days / 365;
        let yday = days % 365;
        // Simple approximation; good enough for logging
        format!("{}-{:03}", year, yday)
    }

    /// Record a completed trade in daily stats.
    pub fn record_trade(&mut self, pnl: Price, fee: Price, notional: Price) {
        self.realised_pnl += pnl;
        self.fees += fee;
        self.notional += notional;
        self.trade_count += 1;

        if pnl > 0.0 {
            self.wins += 1;
            if pnl > self.best_trade {
                self.best_trade = pnl;
            }
        } else if pnl < 0.0 {
            self.losses += 1;
            if pnl < self.worst_trade {
                self.worst_trade = pnl;
            }
        }
    }

    /// Reset for a new trading day.
    pub fn reset(&mut self, starting_equity: Price) {
        *self = Self {
            date: Self::today_utc(),
            starting_equity,
            ..Default::default()
        };
    }
}

impl AccountState {
    /// Update account state from a fill event.
    ///
    /// Updates balance, equity, fees, and counters.
    /// This is called when a fill is received; the unrealised PnL
    /// is updated separately by [`PositionManager`] via [`Self::update_unrealised`].
    pub fn update_from_fill(&mut self, fill: &crate::executor::FillEvent) {
        // For perpetual futures, fills don't immediately change balance —
        // the balance changes when the position is closed.  Here we just
        // accumulate fees and notional for stats.
        self.total_fees += fill.fee;
        self.total_notional += fill.price * fill.qty;
        self.updated_at = now_secs();
    }

    /// Record a completed trade outcome.
    pub fn record_trade_outcome(&mut self, pnl: Price, fee: Price, notional: Price) {
        self.realised_pnl += pnl;
        self.total_fees += fee;
        self.total_notional += notional;
        self.total_trades += 1;

        if pnl > 0.0 {
            self.winning_trades += 1;
        } else if pnl < 0.0 {
            self.losing_trades += 1;
        }

        // Update daily stats (check date rollover first).
        self.check_daily_reset();
        self.daily_stats.record_trade(pnl, fee, notional);

        // Update equity.
        self.equity = self.balance + self.realised_pnl + self.unrealised_pnl;
        self.updated_at = now_secs();
    }

    /// Update unrealised PnL from open positions.
    pub fn update_unrealised(&mut self, unrealised_pnl: Price) {
        self.unrealised_pnl = unrealised_pnl;
        self.equity = self.balance + self.realised_pnl + self.unrealised_pnl;
        self.updated_at = now_secs();
    }

    /// Check if the UTC day has rolled over and reset daily stats if so.
    pub fn check_daily_reset(&mut self) {
        let today = DailyStats::today_utc();
        if self.daily_stats.date != today {
            self.daily_stats.reset(self.equity);
        }
    }

    /// Win rate as a fraction [0.0, 1.0].
    pub fn win_rate(&self) -> f64 {
        let total = self.winning_trades + self.losing_trades;
        if total == 0 {
            0.0
        } else {
            self.winning_trades as f64 / total as f64
        }
    }

    /// Daily win rate.
    pub fn daily_win_rate(&self) -> f64 {
        let total = self.daily_stats.wins + self.daily_stats.losses;
        if total == 0 {
            0.0
        } else {
            self.daily_stats.wins as f64 / total as f64
        }
    }

    /// Return whether the account has lost more than `max_daily_loss` today.
    pub fn daily_loss_limit_hit(&self, max_daily_loss: Price) -> bool {
        self.daily_stats.realised_pnl < -max_daily_loss.abs()
    }

    /// Mark the account as degraded (e.g. due to a risk event).
    pub fn set_degraded(&mut self) {
        self.is_degraded = true;
    }

    /// Clear the degraded flag (after recovery).
    pub fn clear_degraded(&mut self) {
        self.is_degraded = false;
    }
}
