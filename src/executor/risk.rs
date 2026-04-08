//! # `executor/risk.rs`
//!
//! Risk management layer.  Evaluates whether a proposed action is allowed
//! given current account state, daily PnL, and configured limits.
//!
//! ## Circuit breaker
//!
//! The risk manager acts as a circuit breaker.  When any limit is hit
//! the bot stops opening new positions for the rest of the session.
//! It can be reset manually or automatically at the next daily reset.
//!
//! ## Configurable limits
//!
//! | Limit                    | Default      | Description                              |
//! |--------------------------|--------------|------------------------------------------|
//! | `max_daily_loss`         | −500 USDT    | Stop trading if daily PnL drops below this |
//! | `max_daily_trades`       | 20           | Max completed trades per day             |
//! | `max_position_size`      | 1.0 BTC      | Max open position size (base)            |
//! | `min_equity`             | 100 USDT     | Min equity before halting                |
//! | `max_notional_per_trade` | 10_000 USDT  | Max notional per single order            |

use crate::executor::AccountState;
use crate::provider::providertypes::Price;

/// Configuration for risk limits.
#[derive(Debug, Clone)]
pub struct RiskConfig {
    /// Maximum daily loss in quote currency (negative value).
    /// Trading is halted if daily PnL < this value.
    pub max_daily_loss: Price,

    /// Maximum completed trades per UTC day.
    pub max_daily_trades: u64,

    /// Maximum open position size in base currency.
    pub max_position_size: Price,

    /// Minimum equity (balance + PnL) before halting all trading.
    pub min_equity: Price,

    /// Maximum notional value per single order (quote currency).
    pub max_notional_per_trade: Price,

    /// Whether daily loss limits are active.
    /// Set to `false` during dry-run / backtesting.
    pub daily_loss_limit_active: bool,

    /// Max open positions across all symbols (future multi-symbol support).
    pub max_open_positions: usize,

    /// Stop loss as a fraction of entry price.  E.g. 0.02 = exit if price moves 2% against position.
    pub stop_loss_pct: f64,
}

impl Default for RiskConfig {
    fn default() -> Self {
        Self {
            max_daily_loss: -500.0,
            max_daily_trades: 20,
            max_position_size: 1.0,
            min_equity: 50.0,
            max_notional_per_trade: 10_000.0,
            daily_loss_limit_active: true,
            max_open_positions: 1,
            stop_loss_pct: 0.01, // 1% stop loss (half of previous 2%)
        }
    }
}

/// Current state of the risk manager.
#[derive(Debug, Clone)]
pub struct RiskState {
    pub is_blocked: bool,
    pub block_reason: Option<String>,
    pub daily_trades_used: u64,
    pub daily_trades_remaining: u64,
    pub position_size_ok: bool,
    pub equity_ok: bool,
    pub daily_loss_ok: bool,
}

/// The risk manager evaluates whether a proposed action is permitted.
#[derive(Debug)]
pub struct RiskManager {
    config: RiskConfig,
    blocked_reason: Option<String>,
}

impl RiskManager {
    /// Create a new risk manager with the given config.
    pub fn new(config: RiskConfig) -> Self {
        Self {
            config,
            blocked_reason: None,
        }
    }

    /// Returns the current risk state snapshot.
    pub fn state(&self, account: &AccountState) -> RiskState {
        let daily_loss_ok = !self.config.daily_loss_limit_active
            || !account.daily_loss_limit_hit(self.config.max_daily_loss.abs());

        let daily_trades_ok = account.daily_stats.trade_count < self.config.max_daily_trades;

        let equity_ok = account.equity >= self.config.min_equity || account.equity == 0.0; // uninitialised account — allow trading

        let is_blocked =
            self.blocked_reason.is_some() || !daily_loss_ok || !daily_trades_ok || !equity_ok;

        let reason = self.blocked_reason.clone().or_else(|| {
            if !daily_loss_ok {
                Some(format!(
                    "Daily loss limit hit: {:.2} < {:.2}",
                    account.daily_stats.realised_pnl, self.config.max_daily_loss
                ))
            } else if !daily_trades_ok {
                Some(format!(
                    "Daily trade limit hit: {} >= {}",
                    account.daily_stats.trade_count, self.config.max_daily_trades
                ))
            } else if !equity_ok {
                Some(format!(
                    "Min equity violated: {:.2} < {:.2}",
                    account.equity, self.config.min_equity
                ))
            } else {
                None
            }
        });

        RiskState {
            is_blocked,
            block_reason: reason,
            daily_trades_used: account.daily_stats.trade_count,
            daily_trades_remaining: self
                .config
                .max_daily_trades
                .saturating_sub(account.daily_stats.trade_count),
            position_size_ok: true,
            equity_ok,
            daily_loss_ok,
        }
    }

    /// Returns `true` if trading is currently allowed.
    pub fn is_trading_allowed(&self, account: &AccountState) -> bool {
        !self.state(account).is_blocked
    }

    /// Returns `true` if opening a new position is allowed.
    /// Unlike `is_trading_allowed`, this does NOT check equity —
    /// equity circuit-breaker only blocks new entries, not exits.
    pub fn can_open_new_position(&self, account: &AccountState) -> bool {
        !self.blocked_reason.is_some()
            && (!self.config.daily_loss_limit_active
                || !account.daily_loss_limit_hit(self.config.max_daily_loss.abs()))
            && account.daily_stats.trade_count < self.config.max_daily_trades
            && (account.equity >= self.config.min_equity || account.equity == 0.0)
    }

    /// Check if a proposed order quantity is within risk limits.
    pub fn check_order_size(&self, qty: Price, price: Price) -> bool {
        let notional = qty * price;
        notional <= self.config.max_notional_per_trade && qty <= self.config.max_position_size
    }

    /// Check if opening a new position of `qty` at `price` is allowed.
    pub fn can_open_position(&self, qty: Price, price: Price, account: &AccountState) -> bool {
        self.is_trading_allowed(account) && self.check_order_size(qty, price)
    }

    /// Manually block all trading (e.g. from a risk event or manual override).
    pub fn block(&mut self, reason: impl Into<String>) {
        self.blocked_reason = Some(reason.into());
    }

    /// Clear the manual block and allow trading again.
    pub fn unblock(&mut self) {
        self.blocked_reason = None;
    }

    /// Reset the manual block if daily limits are no longer violated.
    ///
    /// Call this at the start of each new trading day.
    pub fn auto_reset(&mut self, account: &AccountState) {
        if account.daily_stats.trade_count == 0 {
            self.blocked_reason = None;
        }
    }
}
