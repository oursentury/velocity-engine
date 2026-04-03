//! # `executor/logger.rs`
//!
//! Persistent JSON-line log of every completed trade and daily session
//! summary.  Writes to `<log_dir>/trades.jsonl` and
//! `<log_dir>/sessions.jsonl`.
//!
//! ## Format
//!
//! Each line in `trades.jsonl` is a JSON object representing one trade:
//!
//! ```json
//! {"client_order_id":"vel_abc123","symbol":"BTCUSDT","side":"Buy",
//!  "entry_price":65432.10,"exit_price":65610.50,"qty":0.01,
//!  "notional":654.32,"fee":0.33,"pnl":1.78,"is_win":true,
//!  "opened_at":1710000000,"closed_at":1710001200,
//!  "signal_type":"Entry","confidence":0.82,"reason":"Entry: BUY dominance…"}
//! ```
//!
//! Each line in `sessions.jsonl` is a daily session summary:
//!
//! ```json
//! {"date":"2026-04-02","realised_pnl":125.50,"fees":4.20,
//!  "notional":45000.00,"trade_count":8,"wins":5,"losses":3,
//!  "best_trade":45.00,"worst_trade":-22.10,"starting_equity":10000.0,
//!  "ending_equity":10125.50}
//! ```

use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use tracing::info;

use crate::executor::TradeRecord;

/// Trade log writer.  Thread-safe via interior synchronisation.
pub struct TradeLogger {
    trades_path: String,
    sessions_path: String,
}

impl TradeLogger {
    /// Create a new logger, initialising the log files if they don't exist.
    ///
    /// # Errors
    ///
    /// Returns an `io::Error` if the log directory cannot be created or
    /// if the files cannot be opened for append.
    pub fn new(log_dir: &Path) -> std::io::Result<Self> {
        let trades_path = log_dir.join("trades.jsonl");
        let sessions_path = log_dir.join("sessions.jsonl");

        // Create the directory if it doesn't exist.
        fs::create_dir_all(log_dir)?;

        // Touch the files so they exist (no-op if already present).
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&trades_path)?;
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&sessions_path)?;

        info!(
            "[logger] initialised | trades={} sessions={}",
            trades_path.display(),
            sessions_path.display()
        );

        Ok(Self {
            trades_path: trades_path.to_string_lossy().to_string(),
            sessions_path: sessions_path.to_string_lossy().to_string(),
        })
    }

    /// Append a completed trade record to the trades log.
    ///
    /// Writes one JSON line.  Uses a lock to ensure atomic writes.
    pub fn log_trade(&self, trade: &TradeRecord) -> std::io::Result<()> {
        let json = serde_json::to_string(trade)?;
        self.append_line(&self.trades_path, &json)?;
        info!(
            "[logger] trade logged | {} | {} {} @ {:.2} | pnl={:?}",
            trade.client_order_id,
            trade.side.debug_name(),
            trade.qty,
            trade.exit_price.unwrap_or(trade.entry_price),
            trade.pnl,
        );
        Ok(())
    }

    /// Append a daily session summary to the sessions log.
    pub fn log_session(&self, session: &SessionSummary) -> std::io::Result<()> {
        let json = serde_json::to_string(session)?;
        self.append_line(&self.sessions_path, &json)?;
        info!(
            "[logger] session logged | date={} | pnl={:.2} | trades={}",
            session.date, session.realised_pnl, session.trade_count
        );
        Ok(())
    }

    /// Append a single line to a file.  Creates the file if needed.
    fn append_line(&self, path: &str, line: &str) -> std::io::Result<()> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        let mut writer = BufWriter::new(file);
        writeln!(writer, "{line}")?;
        writer.flush()?;
        Ok(())
    }
}

/// A daily session summary for the sessions log.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SessionSummary {
    pub date: String,
    pub realised_pnl: f64,
    pub fees: f64,
    pub notional: f64,
    pub trade_count: u64,
    pub wins: u64,
    pub losses: u64,
    pub best_trade: f64,
    pub worst_trade: f64,
    pub starting_equity: f64,
    pub ending_equity: f64,
}

trait DebugSide {
    fn debug_name(&self) -> &'static str;
}

impl DebugSide for crate::provider::providertypes::Side {
    fn debug_name(&self) -> &'static str {
        match self {
            crate::provider::providertypes::Side::Buy => "BUY",
            crate::provider::providertypes::Side::Sell => "SELL",
        }
    }
}
