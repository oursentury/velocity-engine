//! # `executor/clientexec/mod.rs`
//!
//! The **Executor** is the order-execution and account-management layer of
//! the Velocity Engine.  It consumes [`StrategySignal`]s from the [`Emitter`]
//! and translates them into real orders on the exchange.
//!
//! ## Responsibilities
//!
//! | Concern             | Module               | Description                                           |
//! |---------------------|----------------------|-------------------------------------------------------|
//! | Order execution     | `execbybit.rs`       | REST/HTTP client for Bybit spot/perpetuals           |
//! | Position tracking   | `position.rs`        | Open position state, entry price, size, PnL          |
//! | Account state       | `account.rs`         | Balance, equity, daily PnL, session metrics          |
//! | Risk management     | `risk.rs`            | Daily loss limits, max position size, circuit breaker |
//! | Trade logging       | `logger.rs`          | Persistent JSON log of every fill and outcome         |
//! | Observer (ML)       | `observer.rs`        | Optional ML exit suggestions; toggleable at runtime   |
//!
//! ## Signal-to-order flow
//!
//! ```text
//!  Emitter (engine)
//!       │  StrategySignal { signal_type, side, qty, entry_price, … }
//!       ▼
//!  [Executor::handle_signal]
//!       ├─ RiskManager::check()   — daily loss, max position, equity guard
//!       ├─ PositionManager::update() — track open position
//!       └─ BybitClient::place_order() — submit to exchange
//!              │
//!              ▼
//!         FillEvent ←── Bybit WebSocket / poll
//!              │
//!              ▼
//!         TradeLogger::log()  +  AccountState::update()
//! ```

pub mod execbybit;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::Utc;

use tokio::sync::{broadcast, Mutex};
use tracing::{error, info, warn};

use crate::engine::types::{SignalType, StrategySignal};
use crate::provider::providertypes::{Exchange, Price, Qty, Side, Symbol};
use crate::provider::providerengine::ProviderOutput;
use crate::executor::{AccountState, PositionManager, RiskConfig, RiskManager, TradeLogger};

#[derive(Debug, Clone)]
pub enum SyncEvent {
    PositionClosed,
}

/// Unix timestamp in **seconds**.
pub type TsSec = u64;

/// Returns the current Unix timestamp in seconds.
pub fn now_secs() -> TsSec {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Returns the current Unix timestamp in milliseconds.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

// ────────────────────────────────────────────────────────────────
//  Executor configuration
// ────────────────────────────────────────────────────────────────

/// Top-level configuration for the executor.
#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub exchange: Exchange,
    pub symbol: Symbol,
    pub testnet: bool,
    pub api_key: String,
    pub api_secret: String,
    pub risk: RiskConfig,
    pub log_dir: String,
    pub observer_enabled: bool,
    pub max_order_qty: Qty,
    pub default_qty: Qty,
    pub sync_interval_secs: u64,
}

impl ExecutorConfig {
    pub fn from_env() -> Self {
        let testnet = std::env::var("TESTNET")
            .unwrap_or_else(|_| "false".to_string())
            .trim()
            .eq_ignore_ascii_case("true");

        let symbol = std::env::var("SYMBOL").unwrap_or_else(|_| "SOLUSDT".to_string());
        let log_dir = std::env::var("LOG_DIR").unwrap_or_else(|_| "outputs".to_string());

        let (api_key, api_secret) = if testnet {
            (
                std::env::var("BYBIT_DEMO_KEY").unwrap_or_default(),
                std::env::var("BYBIT_DEMO_SECRET").unwrap_or_default(),
            )
        } else {
            (
                std::env::var("BYBIT_LIVE_KEY").unwrap_or_default(),
                std::env::var("BYBIT_LIVE_SECRET").unwrap_or_default(),
            )
        };

        Self {
            exchange: Exchange::Bybit,
            symbol: Symbol::from(symbol.as_str()),
            testnet,
            api_key,
            api_secret,
            risk: RiskConfig::default(),
            log_dir,
            observer_enabled: false,
            max_order_qty: 1.0,
            default_qty: 0.01,
            sync_interval_secs: 5,
        }
    }
}

// ────────────────────────────────────────────────────────────────
//  Order types
// ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderSide {
    Buy,
    Sell,
}

impl From<Side> for OrderSide {
    fn from(s: Side) -> Self {
        match s {
            Side::Buy => OrderSide::Buy,
            Side::Sell => OrderSide::Sell,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderType {
    Market,
    Limit,
    StopLoss,
    TakeProfit,
}

#[derive(Debug, Clone)]
pub struct Order {
    pub client_order_id: String,
    pub exchange_order_id: Option<String>,
    pub symbol: Symbol,
    pub side: OrderSide,
    pub order_type: OrderType,
    pub qty: Qty,
    pub price: Option<Price>,
    pub status: OrderStatus,
    pub submitted_at: TsSec,
    pub updated_at: TsSec,
    pub filled_qty: Qty,
    pub avg_fill_price: Option<Price>,
}

impl Order {
    pub fn new_market(symbol: Symbol, side: OrderSide, qty: Qty) -> Self {
        let now = now_secs();
        Self {
            client_order_id: generate_order_id(),
            exchange_order_id: None,
            symbol,
            side,
            order_type: OrderType::Market,
            qty,
            price: None,
            status: OrderStatus::Pending,
            submitted_at: now,
            updated_at: now,
            filled_qty: 0.0,
            avg_fill_price: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderStatus {
    Pending,
    Submitted,
    PartiallyFilled,
    Filled,
    Cancelled,
    Rejected,
}

fn generate_order_id() -> String {
    use std::time::Instant;
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(Instant::now);
    let elapsed = start.elapsed().as_nanos() as u64;
    format!("vel_{:x}", elapsed)
}

// ────────────────────────────────────────────────────────────────
//  Fill event  (from exchange)
// ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct FillEvent {
    pub exchange_order_id: String,
    pub symbol: Symbol,
    pub side: Side,
    pub qty: Qty,
    pub price: Price,
    pub fee: Qty,
    pub fee_currency: String,
    pub exchange_ts: u64,
    pub received_at: TsSec,
}

/// A completed trade record (one per round-trip).
#[derive(Debug, Clone, serde::Serialize)]
pub struct TradeRecord {
    pub client_order_id: String,
    pub exchange_order_id: String,
    pub symbol: Symbol,
    pub side: Side,
    pub entry_price: Price,
    pub exit_price: Option<Price>,
    pub qty: Qty,
    pub notional: Price,
    pub fee: Qty,
    pub pnl: Option<f64>,
    pub is_win: Option<bool>,
    pub opened_at: TsSec,
    pub closed_at: Option<TsSec>,
    pub signal_type: SignalType,
    pub confidence: f64,
    pub reason: String,
}

// ────────────────────────────────────────────────────────────────
//  Executor  (main orchestrator)
// ────────────────────────────────────────────────────────────────

pub struct Executor {
    pub(crate) config: ExecutorConfig,
    pub(crate) account: Arc<Mutex<AccountState>>,
    pub(crate) positions: Arc<Mutex<PositionManager>>,
    risk: Arc<Mutex<RiskManager>>,
    pub(crate) logger: Arc<TradeLogger>,
    pub(crate) client: execbybit::BybitClient,
    observer_enabled: bool,
    pub(crate) shutdown_flag: Arc<AtomicBool>,
    pub(crate) sync_event_tx: broadcast::Sender<SyncEvent>,
}

impl Executor {
    pub async fn new(config: ExecutorConfig) -> Result<Self, ExecutorError> {
        info!(
            "[executor] initialising | exchange={:?} symbol={} testnet={}",
            config.exchange,
            config.symbol.as_str(),
            config.testnet
        );

        let client = execbybit::BybitClient::new(
            config.api_key.clone(),
            config.api_secret.clone(),
            config.testnet,
        )
        .await?;

        let account = Arc::new(Mutex::new(AccountState::default()));
        let positions = Arc::new(Mutex::new(PositionManager::new(config.symbol.clone())));
        let risk = Arc::new(Mutex::new(RiskManager::new(config.risk.clone())));
        let logger = Arc::new(
            TradeLogger::new(Path::new(&config.log_dir))
                .map_err(|e| ExecutorError::LoggerInit(e.to_string()))?,
        );

        let (sync_event_tx, _sync_event_rx) = broadcast::channel(8);

        let executor = Self {
            config,
            account,
            positions,
            risk,
            logger,
            client,
            observer_enabled: false,
            shutdown_flag: Arc::new(AtomicBool::new(false)),
            sync_event_tx,
        };

        executor.sync_account().await;

        info!("[executor] initialised successfully");
        Ok(executor)
    }

    pub fn set_observer(&mut self, enabled: bool) {
        self.observer_enabled = enabled;
        info!(
            "[executor] observer (ML) {}",
            if enabled { "enabled" } else { "disabled" }
        );
    }

    /// Spawn a background task that periodically syncs positions and account
    /// state from Bybit. This catches externally-closed positions (e.g. from
    /// the exchange UI) so the executor stays consistent with the real account.
    pub fn start_background_sync(
        account: Arc<Mutex<AccountState>>,
        positions: Arc<Mutex<PositionManager>>,
        client: execbybit::BybitClient,
        shutdown_flag: Arc<AtomicBool>,
        symbol: Symbol,
        sync_interval_secs: u64,
        sync_event_tx: broadcast::Sender<SyncEvent>,
    ) where
        broadcast::Sender<SyncEvent>: Clone,
    {
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(tokio::time::Duration::from_secs(sync_interval_secs));
            loop {
                ticker.tick().await;
                if shutdown_flag.load(Ordering::Relaxed) {
                    break;
                }

                if !client.has_credentials() {
                    continue;
                }

                let positions_api = match client.get_positions(&symbol).await {
                    Ok(p) => p,
                    Err(e) => {
                        warn!("[executor] periodic sync failed to fetch positions: {e}");
                        continue;
                    }
                };

                let has_position = positions_api.iter().any(|p| {
                    p.size.as_ref()
                        .and_then(|s| s.parse::<f64>().ok())
                        .map(|s| s > 0.0)
                        .unwrap_or(false)
                });

                {
                    let mut pos_guard = positions.lock().await;
                    if !has_position && pos_guard.current().is_some() {
                        warn!(
                            "[executor] externally closed position detected — clearing internal state"
                        );
                        pos_guard.clear_position();
                        let _ = sync_event_tx.send(SyncEvent::PositionClosed);
                    }
                }

                if !client.has_credentials() {
                    continue;
                }

                let positions_api = match client.get_positions(&symbol).await {
                    Ok(p) => p,
                    Err(e) => {
                        warn!("[executor] periodic sync failed to fetch positions: {e}");
                        continue;
                    }
                };

                let has_position = positions_api.iter().any(|p| {
                    p.size.as_ref()
                        .and_then(|s| s.parse::<f64>().ok())
                        .map(|s| s > 0.0)
                        .unwrap_or(false)
                });

                {
                    let mut pos_guard = positions.lock().await;
                    if !has_position && pos_guard.current().is_some() {
                        warn!(
                            "[executor] externally closed position detected — clearing internal state"
                        );
                        pos_guard.clear_position();
                    }
                }

                let balance = match client.get_balance().await {
                    Ok(b) => b,
                    Err(e) => {
                        warn!("[executor] periodic sync failed to fetch balance: {e}");
                        continue;
                    }
                };

                let mut acc_guard = account.lock().await;
                acc_guard.balance = balance;
                acc_guard.equity = balance;
            }
            info!("[executor] background sync task stopped");
        });

        info!(
            "[executor] background sync started | interval={}s",
            sync_interval_secs
        );
    }

    pub fn subscribe_sync_events(&self) -> broadcast::Receiver<SyncEvent> {
        self.sync_event_tx.subscribe()
    }

    /// Sync open positions and account balance from Bybit, then update
    /// internal state. Detects externally-closed positions.
    async fn sync_positions_from_exchange(&self) {
        if !self.client.has_credentials() {
            return;
        }

        let positions = match self.client.get_positions(&self.config.symbol).await {
            Ok(p) => p,
            Err(e) => {
                warn!("[executor] periodic sync failed to fetch positions: {e}");
                return;
            }
        };

        let mut pos_guard = self.positions.lock().await;
        let has_position = positions.iter().any(|p| {
            p.size.as_ref()
                .and_then(|s| s.parse::<f64>().ok())
                .map(|s| s > 0.0)
                .unwrap_or(false)
        });

        if !has_position && pos_guard.current().is_some() {
            warn!(
                "[executor] externally closed position detected — clearing internal state"
            );
            pos_guard.clear_position();
        }

        drop(pos_guard);

        let balance = match self.client.get_balance().await {
            Ok(b) => b,
            Err(e) => {
                warn!("[executor] periodic sync failed to fetch balance: {e}");
                return;
            }
        };

        let mut acc_guard = self.account.lock().await;
        acc_guard.balance = balance;
        acc_guard.equity = balance;
        drop(acc_guard);
    }

    /// Sync account state and open positions from Bybit at startup.
    pub async fn sync_account(&self) {
        if !self.client.has_credentials() {
            info!("[executor] no credentials — skipping account sync");
            return;
        }

        let balance = match self.client.get_balance().await {
            Ok(b) => {
                info!("[executor] balance synced | available={:.4} USDT", b);
                b
            }
            Err(e) => {
                warn!("[executor] failed to fetch balance: {e}");
                0.0
            }
        };

        let positions = match self.client.get_positions(&self.config.symbol).await {
            Ok(p) => {
                info!("[executor] positions synced | count={}", p.len());
                p
            }
            Err(e) => {
                warn!("[executor] failed to fetch positions: {e}");
                vec![]
            }
        };

        let unrealised_pnl: Price = positions
            .iter()
            .filter_map(|p| {
                let size: f64 = p.size.as_ref()?.parse().ok()?;
                let upnl: f64 = p.unrealised_pnl.as_ref()?.parse().ok()?;
                Some(upnl * size.signum())
            })
            .sum();

        let mut account_guard = self.account.lock().await;
        account_guard.balance = balance;
        account_guard.equity = balance + unrealised_pnl;
        account_guard.unrealised_pnl = unrealised_pnl;
        account_guard.daily_stats.starting_equity = account_guard.equity;

        let mut pos_guard = self.positions.lock().await;
        for pos in &positions {
            let size: f64 = match pos.size.as_ref().and_then(|s| s.parse::<f64>().ok()) {
                Some(s) if s > 0.0 => s.abs(),
                _ => continue,
            };
            let entry_price: Price = match pos.avg_price.as_ref().and_then(|p| p.parse().ok()) {
                Some(p) if p > 0.0 => p,
                _ => continue,
            };
            let side = pos.side.as_ref()
                .and_then(|s| match s.as_str() {
                    "Buy" => Some(crate::provider::providertypes::Side::Buy),
                    "Sell" => Some(crate::provider::providertypes::Side::Sell),
                    _ => None,
                })
                .unwrap_or(crate::provider::providertypes::Side::Buy);

            let last_price = entry_price;
            pos_guard.set_from_api(side, size, entry_price, last_price);
        }
    }

    pub async fn handle_signal(&self, signal: &StrategySignal) -> Result<(), ExecutorError> {
        info!(
            "[executor] signal received | type={:?} side={:?} qty={}",
            signal.signal_type, signal.side, signal.quantity
        );

        let account_snap = { self.account.lock().await.clone() };
        let risk_guard = self.risk.lock().await;

        if !risk_guard.is_trading_allowed(&account_snap) {
            drop(risk_guard);
            warn!("[executor] risk check failed — trading blocked");
            return Err(ExecutorError::RiskBlocked);
        }
        drop(risk_guard);

        match signal.signal_type {
            SignalType::Entry => self.execute_entry(signal).await,
            SignalType::Exit => self.execute_exit(signal).await,
            SignalType::ScaleIn => self.execute_scale_in(signal).await,
        }
    }

    async fn execute_entry(&self, signal: &StrategySignal) -> Result<(), ExecutorError> {
        if self.positions.lock().await.current().is_some() {
            return Err(ExecutorError::AlreadyInPosition);
        }

        let qty = signal.quantity.min(self.config.max_order_qty);
        if qty <= 0.0 {
            return Err(ExecutorError::InvalidQuantity(qty));
        }

        let order = Order::new_market(self.config.symbol.clone(), signal.side.into(), qty);

        info!(
            "[executor] submitting entry order | id={} side={:?} qty={}",
            order.client_order_id, order.side, order.qty
        );

        match self.client.place_order(&order, &self.config.symbol).await {
            Ok(filled) => {
                self.record_fill(&filled, signal).await;
                Ok(())
            }
            Err(e) => {
                error!("[executor] order failed: {e}");
                Err(ExecutorError::OrderFailed(e.to_string()))
            }
        }
    }

    async fn execute_exit(&self, signal: &StrategySignal) -> Result<(), ExecutorError> {
        let pos = {
            let positions = self.positions.lock().await;
            positions.current().cloned()
        };

        let pos = pos.ok_or(ExecutorError::NoPosition)?;

        let exit_side = match pos.side {
            Side::Buy => OrderSide::Sell,
            Side::Sell => OrderSide::Buy,
        };

        let order = Order::new_market(self.config.symbol.clone(), exit_side, pos.qty);

        info!(
            "[executor] submitting exit order | id={} side={:?} qty={}",
            order.client_order_id, order.side, order.qty
        );

        match self.client.place_order(&order, &self.config.symbol).await {
            Ok(filled) => {
                self.record_fill(&filled, signal).await;
                self.positions.lock().await.close_position(filled.price);
                Ok(())
            }
            Err(e) => {
                error!("[executor] exit order failed: {e}");
                Err(ExecutorError::OrderFailed(e.to_string()))
            }
        }
    }

    async fn execute_scale_in(&self, signal: &StrategySignal) -> Result<(), ExecutorError> {
        let qty = signal.quantity.min(self.config.max_order_qty);
        let order = Order::new_market(self.config.symbol.clone(), signal.side.into(), qty);

        match self.client.place_order(&order, &self.config.symbol).await {
            Ok(filled) => {
                self.record_fill(&filled, signal).await;
                Ok(())
            }
            Err(e) => Err(ExecutorError::OrderFailed(e.to_string())),
        }
    }

    async fn record_fill(&self, fill: &FillEvent, signal: &StrategySignal) {
        let record = TradeRecord {
            client_order_id: fill.exchange_order_id.clone(),
            exchange_order_id: fill.exchange_order_id.clone(),
            symbol: fill.symbol.clone(),
            side: fill.side,
            entry_price: fill.price,
            exit_price: None,
            qty: fill.qty,
            notional: fill.price * fill.qty,
            fee: fill.fee,
            pnl: None,
            is_win: None,
            opened_at: now_secs(),
            closed_at: None,
            signal_type: signal.signal_type,
            confidence: signal.confidence,
            reason: signal.reason.clone(),
        };

        if let Err(e) = self.logger.log_trade(&record) {
            error!("[executor] failed to log trade: {e}");
        }

        let mut positions = self.positions.lock().await;
        positions.apply_fill(fill);

        let mut account = self.account.lock().await;
        account.update_from_fill(fill);
    }

    pub async fn process_provider_output(&self, _output: &ProviderOutput) {
        // Placeholder for future user-data WebSocket integration.
    }

    pub async fn account_state(&self) -> AccountState {
        self.account.lock().await.clone()
    }

    pub async fn current_position(&self) -> Option<crate::executor::position::Position> {
        self.positions.lock().await.current().cloned()
    }

    pub async fn risk_state(&self) -> crate::executor::risk::RiskState {
        let account_snap = self.account.lock().await.clone();
        self.risk.lock().await.state(&account_snap)
    }

    /// Signal the background sync task to stop.
    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::Relaxed);
        info!("[executor] shutdown signal sent");
    }

    pub async fn flush(&self) {
        let account = self.account.lock().await.clone();
        let ending_equity = account.equity;
        let summary = crate::executor::logger::SessionSummary {
            date: Utc::now().format("%Y-%m-%d").to_string(),
            realised_pnl: account.daily_stats.realised_pnl,
            fees: account.daily_stats.fees,
            notional: account.daily_stats.notional,
            trade_count: account.daily_stats.trade_count,
            wins: account.daily_stats.wins,
            losses: account.daily_stats.losses,
            best_trade: account.daily_stats.best_trade,
            worst_trade: account.daily_stats.worst_trade,
            starting_equity: account.daily_stats.starting_equity,
            ending_equity,
        };
        if let Err(e) = self.logger.log_session(&summary) {
            error!("[executor] failed to log session summary: {e}");
        }
    }
}

// ────────────────────────────────────────────────────────────────
//  Error types
// ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub enum ExecutorError {
    RiskBlocked,
    NoPosition,
    AlreadyInPosition,
    OrderFailed(String),
    ExchangeError(String),
    LoggerInit(String),
    InvalidQuantity(Qty),
    ClientInit(String),
    ObserverNotAvailable,
}

impl std::fmt::Display for ExecutorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExecutorError::RiskBlocked => write!(f, "Risk rules blocked this action"),
            ExecutorError::NoPosition => write!(f, "No open position to act on"),
            ExecutorError::AlreadyInPosition => write!(f, "Already in a position — entry blocked"),
            ExecutorError::OrderFailed(msg) => write!(f, "Order failed: {msg}"),
            ExecutorError::ExchangeError(msg) => write!(f, "Exchange error: {msg}"),
            ExecutorError::LoggerInit(msg) => write!(f, "Logger init failed: {msg}"),
            ExecutorError::InvalidQuantity(q) => write!(f, "Invalid quantity: {q}"),
            ExecutorError::ClientInit(msg) => write!(f, "Client init failed: {msg}"),
            ExecutorError::ObserverNotAvailable => write!(f, "Observer (ML) not available"),
        }
    }
}

impl std::error::Error for ExecutorError {}
