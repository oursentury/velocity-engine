use crate::provider::providertypes::{Price, Qty, Side};

/// A trade signal produced by the emitter.
#[derive(Debug, Clone)]
pub struct StrategySignal {
    /// Signal type.
    pub signal_type: SignalType,

    /// Which side to trade on.
    pub side: Side,

    /// Suggested order quantity in base currency.
    pub quantity: Qty,

    /// Estimated entry price (mid-price at signal time).
    pub entry_price: Option<Price>,

    /// Stop-loss price (optional, for risk management).
    pub stop_loss: Option<Price>,

    /// Take-profit price (optional).
    pub take_profit: Option<Price>,

    /// Confidence score in [0.0, 1.0], derived from dominance and thinness.
    pub confidence: f64,

    /// Why this signal was emitted (for debugging/logging).
    pub reason: String,

    /// Window duration (seconds) of the primary trigger.
    pub trigger_window_secs: u64,

    /// Net imbalance of the trigger window.
    pub trigger_imbalance: f64,

    /// Passive book quantity at the trigger moment.
    pub passive_book_qty: Qty,
}

/// Signal types the executor can act on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SignalType {
    /// Enter a new position in the indicated direction.
    Entry,

    /// Exit an existing position (take profit, stop loss, or momentum exit).
    Exit,

    /// Increase size on an existing position.
    ScaleIn,
}

/// Reason for an exit signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitReason {
    /// Passive liquidity thickened beyond threshold.
    LiquidityThickened,

    /// Dominance in the flow window dropped below threshold.
    MomentumLoss,

    /// Opposing side became dominant in a short window.
    OpposingSide,

    /// Stop-loss price was hit.
    StopLoss,

    /// Take-profit price was hit.
    TakeProfit,

    /// Book became stale (feed reconnected).
    BookStale,
}
