//! # `executor/clientexec/executor.rs`
//!
//! The **Executor** is the order-execution and account-management layer of
//! the Velocity Engine.  It consumes [`StrategySignal`]s from the [`Emitter`]
//! and translates them into real orders on the exchange.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::Utc;

use tokio::sync::{broadcast, Mutex};
use tracing::{debug, error, info, warn};

use crate::engine::types::{SignalType, StrategySignal};
use crate::provider::providertypes::{Exchange, Price, Qty, Side, Symbol};
use crate::provider::providerengine::ProviderOutput;
use crate::executor::{AccountState, PositionManager, RiskConfig, RiskManager, TradeLogger};

#[derive(Debug, Clone)]
pub enum SyncEvent {
    PositionClosed,
    CircuitBreakerTriggered,
}

pub type TsSec = u64;

pub fn now_secs() -> TsSec {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub exchange: Exchange,
    pub symbol: Symbol,
    pub testnet: bool,
    pub api_key: String,
    pub api_secret: String,
    pub risk: RiskConfig,
    pub log_dir: String,
    pub max_order_qty: Qty,
    pub default_qty: Qty,
    pub min_qty: Qty,
    pub sync_interval_secs: u64,
    pub stop_loss_ticks: u32,
    pub tick_size: f64,
    pub take_profit_pct: f64,
    pub price_scale: u32, // Bybit price scale (10^decimal_places). E.g., 1000000 for 6 decimals
}

impl ExecutorConfig {
    pub fn from_env() -> Self {
        let testnet = std::env::var("TESTNET")
            .unwrap_or_else(|_| "false".to_string())
            .trim()
            .eq_ignore_ascii_case("true");

        let symbol = std::env::var("SYMBOL").unwrap_or_else(|_| "SOLUSDT".to_string());
        let log_dir = std::env::var("LOG_DIR")
            .map(|d| format!("{}/{}", d, symbol.to_lowercase()))
            .unwrap_or_else(|_| format!("outputs/{}", symbol.to_lowercase()));

        let stop_loss_pct = std::env::var("STOP_LOSS_PCT")
            .unwrap_or_else(|_| "0.01".to_string())
            .parse::<f64>()
            .unwrap_or(0.01);

        let min_qty = std::env::var("MIN_QTY")
            .unwrap_or_else(|_| "0.01".to_string())
            .parse::<f64>()
            .unwrap_or(0.01);

        let max_open_positions = std::env::var("MAX_OPEN_POSITIONS")
            .unwrap_or_else(|_| "3".to_string())
            .parse::<usize>()
            .unwrap_or(3);

        let stop_loss_ticks: u32 = std::env::var("SL_TICKS")
            .unwrap_or_else(|_| "0".to_string())
            .parse::<u32>()
            .unwrap_or(0);

        let tick_size: f64 = std::env::var("TICK_SIZE")
            .unwrap_or_else(|_| "0.00001".to_string())
            .parse::<f64>()
            .unwrap_or(0.00001);

        let take_profit_pct: f64 = std::env::var("TAKE_PROFIT_PCT")
            .unwrap_or_else(|_| "0.015".to_string())
            .parse::<f64>()
            .unwrap_or(0.015);

        let price_scale: u32 = std::env::var("PRICE_SCALE")
            .unwrap_or_else(|_| "1000000".to_string())
            .parse::<u32>()
            .unwrap_or(1000000);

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
            risk: RiskConfig {
                stop_loss_pct,
                max_open_positions,
                ..RiskConfig::default()
            },
            log_dir,
            max_order_qty: 10000.0,
            default_qty: 0.01,
            min_qty,
            sync_interval_secs: 5,
            stop_loss_ticks,
            tick_size,
            take_profit_pct,
            price_scale,
        }
    }
}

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
    pub stop_loss_price: Option<Price>,
    pub take_profit_price: Option<Price>,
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
            stop_loss_price: None,
            take_profit_price: None,
            status: OrderStatus::Pending,
            submitted_at: now,
            updated_at: now,
            filled_qty: 0.0,
            avg_fill_price: None,
        }
    }

    pub fn with_stop_loss(mut self, stop_loss_price: Price) -> Self {
        self.stop_loss_price = Some(stop_loss_price);
        self
    }

    pub fn with_take_profit(mut self, take_profit_price: Price) -> Self {
        self.take_profit_price = Some(take_profit_price);
        self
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
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let start = START.get_or_init(Instant::now);
    let elapsed = start.elapsed().as_nanos() as u64;
    let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("vel_{:x}_{:04x}", elapsed, seq)
}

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

pub struct Executor {
    pub(crate) config: ExecutorConfig,
    pub(crate) account: Arc<Mutex<AccountState>>,
    pub(crate) positions: Arc<Mutex<PositionManager>>,
    risk: Arc<Mutex<RiskManager>>,
    pub(crate) logger: Arc<TradeLogger>,
    pub(crate) client: super::execbybit::BybitClient,
    pub(crate) shutdown_flag: Arc<AtomicBool>,
    pub(crate) sync_event_tx: broadcast::Sender<SyncEvent>,
    last_trade_pnl: Arc<Mutex<Option<f64>>>,
    entry_in_progress: Arc<AtomicBool>,
}

impl Executor {
    pub async fn new(config: ExecutorConfig) -> Result<Self, ExecutorError> {
        info!(
            "[executor] initialising | exchange={:?} symbol={} testnet={}",
            config.exchange,
            config.symbol.as_str(),
            config.testnet
        );

        let client = super::execbybit::BybitClient::new(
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
            shutdown_flag: Arc::new(AtomicBool::new(false)),
            sync_event_tx,
            last_trade_pnl: Arc::new(Mutex::new(None)),
            entry_in_progress: Arc::new(AtomicBool::new(false)),
        };

        executor.sync_account().await;

        info!("[executor] initialised successfully");
        Ok(executor)
    }


    pub async fn take_last_trade_pnl(&self) -> Option<f64> {
        self.last_trade_pnl.lock().await.take()
    }

    pub fn start_background_sync(
        account: Arc<Mutex<AccountState>>,
        positions: Arc<Mutex<PositionManager>>,
        client: super::execbybit::BybitClient,
        shutdown_flag: Arc<AtomicBool>,
        symbol: Symbol,
        sync_interval_secs: u64,
        min_equity: Price,
        sync_event_tx: broadcast::Sender<SyncEvent>,
    ) {
        tokio::spawn(async move {
            let mut ticker =
                tokio::time::interval(tokio::time::Duration::from_secs(sync_interval_secs));
            loop {
                ticker.tick().await;
                if shutdown_flag.load(Ordering::Relaxed) {
                    break;
                }

                if !client.has_credentials() {
                    continue;
                }

                let balance = match client.get_balance().await {
                    Ok(b) => b,
                    Err(e) => {
                        warn!("[executor] periodic sync failed to fetch balance: {e}");
                        continue;
                    }
                };

                let positions_api = match client.get_positions(&symbol).await {
                    Ok(p) => p,
                    Err(e) => {
                        warn!("[executor] periodic sync failed to fetch positions: {e}");
                        continue;
                    }
                };

                let has_position = positions_api.iter().any(|p| {
                    p.size
                        .as_ref()
                        .and_then(|s| s.parse::<f64>().ok())
                        .map(|s| s > 0.0)
                        .unwrap_or(false)
                });

                let unrealised_pnl: Price = positions_api
                    .iter()
                    .filter_map(|p| {
                        let size: f64 = p.size.as_ref()?.parse().ok()?;
                        let upnl: f64 = p.unrealised_pnl.as_ref()?.parse().ok()?;
                        Some(upnl * size.signum())
                    })
                    .sum();

                let equity = balance + unrealised_pnl;

                let mut acc_guard = account.lock().await;
                acc_guard.balance = balance;
                acc_guard.equity = equity;
                acc_guard.unrealised_pnl = unrealised_pnl;
                drop(acc_guard);

                // Only check equity circuit breaker when we have a valid balance
                // If balance is 0 and we have unrealised pnl, equity could be misleading
                if balance > 0.0 && equity < min_equity {
                    warn!(
                        "[executor] equity circuit breaker: equity={:.2} < min_equity={:.2}",
                        equity, min_equity
                    );
                    let has_pos = {
                        let pos_guard = positions.lock().await;
                        pos_guard.current().is_some()
                    };
                    if has_pos {
                        let _ = sync_event_tx.send(SyncEvent::CircuitBreakerTriggered);
                    } else {
                        warn!("[executor] circuit breaker triggered but no position to close");
                    }
                    continue;
                }

                {
                    let mut pos_guard = positions.lock().await;
                    if !has_position && pos_guard.current().is_some() {
                        if let Some(pos) = pos_guard.current.as_ref() {
                            let held_secs = pos.opened_at.elapsed().as_secs();
                            warn!(
                                "[executor] externally closed position detected — clearing internal state | held={}s entry={:.6} side={:?}",
                                held_secs, pos.entry_price, pos.side
                            );
                        }
                        pos_guard.clear_position();
                        let _ = sync_event_tx.send(SyncEvent::PositionClosed);
                    }
                }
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

    /// Place an order with exponential-backoff retry.
    ///
    /// Retries up to `max_retries` times on failure.
    /// Delays: 500ms, 1s, 2s, 4s, … capped at 4s.
    async fn place_order_with_retry(
        &self,
        order: &Order,
        max_retries: u32,
    ) -> Result<FillEvent, ExecutorError> {
        let mut last_err = ExecutorError::OrderFailed("no attempts made".into());
        for attempt in 0..=max_retries {
            if attempt > 0 {
                let delay_ms = 500 * 2u64.pow((attempt - 1).min(3));
                tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                warn!(
                    "[executor] order retry {}/{} after {}ms",
                    attempt, max_retries, delay_ms
                );
            }
            match self.client.place_order(order, &self.config.symbol).await {
                Ok(fill) => return Ok(fill),
                Err(e) => {
                    last_err = ExecutorError::OrderFailed(format!("{e}"));
                    error!(
                        "[executor] order attempt {}/{} failed: {}",
                        attempt + 1,
                        max_retries + 1,
                        last_err
                    );
                }
            }
        }
        Err(last_err)
    }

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
            p.size
                .as_ref()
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
        if account_guard.daily_stats.starting_equity == 0.0 {
            account_guard.daily_stats.starting_equity = account_guard.equity;
        }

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
            let side = pos
                .side
                .as_ref()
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

        // Check if we have an open position
        let has_position = {
            let pos_guard = self.positions.lock().await;
            pos_guard.current().is_some()
        };

        // If in position and receiving opposing side signal → treat as exit
        // This handles cases where emitter sends opposing signal to close position
        if has_position {
            let current_pos = {
                let pos_guard = self.positions.lock().await;
                pos_guard.current().cloned()
            };
            if let Some(pos) = current_pos {
                if pos.side != signal.side {
                    debug!(
                        "[executor] opposing signal while in position → treating as exit (position={:?}, signal={:?})",
                        pos.side, signal.side
                    );
                    return self.execute_exit(signal).await;
                }
            }
        }

        match signal.signal_type {
            SignalType::Entry => self.execute_entry(signal).await,
            SignalType::Exit => self.execute_exit(signal).await,
            SignalType::ScaleIn => self.execute_scale_in(signal).await,
        }
    }

    async fn execute_entry(&self, signal: &StrategySignal) -> Result<(), ExecutorError> {
        // Prevent concurrent entries from starting while one is in flight
        if self.entry_in_progress.compare_exchange(
            false,
            true,
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
        ).is_err() {
            return Err(ExecutorError::AlreadyInPosition);
        }

        // Acquire positions lock first to ensure atomic check + execute
        let mut positions_guard = self.positions.lock().await;
        
        // Check if already in position
        if positions_guard.current().is_some() {
            self.entry_in_progress.store(false, std::sync::atomic::Ordering::SeqCst);
            return Err(ExecutorError::AlreadyInPosition);
        }

        // Re-check risk after acquiring positions lock to avoid TOCTOU race
        let account_snap = { self.account.lock().await.clone() };
        let risk_guard = self.risk.lock().await;
        if !risk_guard.can_open_new_position(&account_snap) {
            self.entry_in_progress.store(false, std::sync::atomic::Ordering::SeqCst);
            return Err(ExecutorError::RiskBlocked);
        }
        drop(risk_guard);

        let qty = signal.quantity.max(self.config.min_qty).min(self.config.max_order_qty);
        if qty <= 0.0 {
            self.entry_in_progress.store(false, std::sync::atomic::Ordering::SeqCst);
            return Err(ExecutorError::InvalidQuantity(qty));
        }

        let notional = qty * signal.entry_price.unwrap_or(0.0);
        if notional < 5.0 {
            let needed = (5.0 / signal.entry_price.unwrap_or(1.0)).ceil();
            self.entry_in_progress.store(false, std::sync::atomic::Ordering::SeqCst);
            return Err(ExecutorError::InvalidQuantity(needed));
        }

        // Drop positions lock before making HTTP call
        drop(positions_guard);

        // Create market order
        let order = Order::new_market(self.config.symbol.clone(), signal.side.into(), qty);
        
        // Compute SL/TP prices using the estimated entry price from signal
        // These will be replaced by actual SL/TP after fill
        let estimated_sl = signal.stop_loss;
        let estimated_tp = signal.take_profit;
        
        info!(
            "[executor] submitting entry order | id={} side={:?} qty={} estimated_sl={:.6} estimated_tp={:.6}",
            order.client_order_id, 
            order.side, 
            order.qty,
            estimated_sl.unwrap_or(0.0),
            estimated_tp.unwrap_or(0.0)
        );

        let res = match self.place_order_with_retry(&order, 3).await {
            Ok(filled) => {
                self.record_fill(&filled, signal, None, None, None, order.client_order_id.clone(), None, None)
                    .await;
                
                // Send SL/TP orders with actual fill price
                self.send_protection_orders(filled.price, signal.side, qty, estimated_sl, estimated_tp).await;
                
                Ok(())
            }
            Err(e) => {
                error!("[executor] order failed: {e}");
                Err(ExecutorError::OrderFailed(e.to_string()))
            }
        };

        self.entry_in_progress.store(false, std::sync::atomic::Ordering::SeqCst);
        res
    }

    async fn send_protection_orders(
        &self,
        entry_price: Price,
        side: Side,
        _qty: Qty,
        _estimated_sl: Option<Price>,
        _estimated_tp: Option<Price>,
    ) {
        // Compute stop loss distance from entry price
        let sl_distance = if self.config.stop_loss_ticks > 0 && self.config.tick_size > 0.0 {
            (self.config.stop_loss_ticks as f64) * self.config.tick_size
        } else {
            entry_price * self.config.risk.stop_loss_pct
        };

        // Trigger price is the entry price - this is where trailing activates
        let trigger_price = entry_price;

        info!(
            "[executor] setting trailing stop | entry={:.6} side={:?} ticks={} tick_size={} distance={:.6}",
            entry_price, side, self.config.stop_loss_ticks, self.config.tick_size, sl_distance
        );

        // Use Bybit native trailing stop
        let order_side: OrderSide = side.into();
        if let Err(e) = self.client
            .set_trailing_stop(&self.config.symbol, order_side, trigger_price, sl_distance)
            .await
        {
            warn!("[executor] trailing stop failed: {e}");
        }
    }

    async fn execute_exit(&self, signal: &StrategySignal) -> Result<(), ExecutorError> {
        let (pos, positions_guard) = {
            let positions = self.positions.lock().await;
            let pos = positions.current().cloned();
            (pos, positions)
        };

        let pos = pos.ok_or(ExecutorError::NoPosition)?;
        drop(positions_guard);

        // Re-check that the position still exists at the moment we are about to exit.
        // This guards against a race where background sync clears the position after
        // we prepared the exit but before we place the exit order.
        if self.positions.lock().await.current().is_none() {
            // Use info level for this internal guard to avoid requiring the debug macro
            info!("[executor] exit aborted: position no longer exists");
            return Err(ExecutorError::NoPosition);
        }

        let exit_side = match pos.side {
            Side::Buy => OrderSide::Sell,
            Side::Sell => OrderSide::Buy,
        };

        let order = Order::new_market(self.config.symbol.clone(), exit_side, pos.qty);
        let client_order_id = order.client_order_id.clone();
        let _opened_at = pos.opened_at_secs;
        let expected_exit_side = Some(pos.side); // For exit validation

        info!(
            "[executor] submitting exit order | id={} side={:?} qty={}",
            order.client_order_id, order.side, order.qty
        );

        match self.place_order_with_retry(&order, 5).await {
            Ok(filled) => {
                let pnl = match pos.side {
                    Side::Buy => {
                        (filled.price - pos.entry_price) * pos.qty - pos.fees - filled.fee
                    }
                    Side::Sell => {
                        (pos.entry_price - filled.price) * pos.qty - pos.fees - filled.fee
                    }
                };
                
                // Store PNL for consolidation timer
                *self.last_trade_pnl.lock().await = Some(pnl);
                
                let total_fees = pos.fees + filled.fee;
                let opened_at = now_secs().saturating_sub(pos.opened_at.elapsed().as_secs());
                self.record_fill(&filled, signal, Some(pos.entry_price), Some(pnl), Some(opened_at), client_order_id, expected_exit_side, Some(total_fees))
                    .await;
                Ok(())
            }
            Err(e) => {
                error!("[executor] exit order failed: {e}");
                Err(ExecutorError::OrderFailed(e.to_string()))
            }
        }
    }

    async fn execute_scale_in(&self, signal: &StrategySignal) -> Result<(), ExecutorError> {
        if self.positions.lock().await.current().is_none() {
            return Err(ExecutorError::NoPosition);
        }

        let qty = signal.quantity.min(self.config.max_order_qty);
        let order = Order::new_market(self.config.symbol.clone(), signal.side.into(), qty);

        match self.place_order_with_retry(&order, 3).await {
            Ok(filled) => {
                self.record_fill(&filled, signal, None, None, None, order.client_order_id.clone(), None, None)
                    .await;
                Ok(())
            }
            Err(e) => Err(ExecutorError::OrderFailed(e.to_string())),
        }
    }

    async fn record_fill(
        &self,
        fill: &FillEvent,
        signal: &StrategySignal,
        entry_price: Option<Price>,
        unrealised_pnl: Option<f64>,
        opened_at: Option<TsSec>,
        client_order_id: String,
        expected_exit_side: Option<Side>,
        total_fees: Option<Qty>,
    ) {
        let mut positions = self.positions.lock().await;
        let mut account = self.account.lock().await;

        if let Some(pnl) = unrealised_pnl {
            // Validate exit: position side is pos.side, to close we submit opposite,
            // so if fill.side == pos.side, that's an error (same-side fill)
            if let Some(pos) = positions.current.as_ref() {
                if fill.side == pos.side {
                    warn!(
                        "[executor] ERRONEOUS SAME-SIDE exit fill: position={:?}, fill={:?}",
                        pos.side, fill.side
                    );
                }
            }

            let is_win = Some(pnl > 0.0);
            let closed_at = Some(now_secs());

            // Log trade closed to console
            info!(
                "[executor] TRADE CLOSED | {} @ {:.2} | PnL: {:.4} | {}",
                fill.side.debug_name(),
                fill.price,
                pnl,
                if is_win.unwrap() { "WIN" } else { "LOSS" }
            );

            let record = TradeRecord {
                client_order_id,
                exchange_order_id: fill.exchange_order_id.clone(),
                symbol: fill.symbol.clone(),
                side: fill.side,
                entry_price: entry_price.unwrap_or(fill.price),
                exit_price: Some(fill.price),
                qty: fill.qty,
                notional: fill.price * fill.qty,
                fee: total_fees.unwrap_or(fill.fee),
                pnl: Some(pnl),
                is_win,
                opened_at: opened_at.unwrap_or_else(now_secs),
                closed_at,
                signal_type: signal.signal_type,
                confidence: signal.confidence,
                reason: signal.reason.clone(),
            };

            if let Err(e) = self.logger.log_trade(&record) {
                error!("[executor] failed to log trade: {e}");
            }

            // Log trade opened to console
            info!(
                "[executor] TRADE OPENED | {} @ {:.2} | qty: {:.4} | conf: {:.2}",
                fill.side.debug_name(),
                fill.price,
                fill.qty,
                signal.confidence
            );

            account.record_trade_outcome(pnl, total_fees.unwrap_or(fill.fee), fill.price * fill.qty);
            positions.current = None;
        } else {
            let record = TradeRecord {
                client_order_id,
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

            account.update_from_fill(fill);
            positions.apply_fill(fill);
        }
    }

    pub async fn force_close_all(&self) -> Result<(), ExecutorError> {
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
        let client_order_id = order.client_order_id.clone();

        info!(
            "[executor] force-closing position | id={} side={:?} qty={}",
            order.client_order_id, order.side, order.qty
        );

        match self.place_order_with_retry(&order, 5).await {
            Ok(filled) => {
                let pnl = match pos.side {
                    Side::Buy => {
                        (filled.price - pos.entry_price) * pos.qty - pos.fees - filled.fee
                    }
                    Side::Sell => {
                        (pos.entry_price - filled.price) * pos.qty - pos.fees - filled.fee
                    }
                };
                let total_fees = pos.fees + filled.fee;
                let fake_signal = StrategySignal {
                    signal_type: SignalType::Exit,
                    side: pos.side,
                    quantity: pos.qty,
                    entry_price: Some(pos.entry_price),
                    stop_loss: None,
                    take_profit: None,
                    confidence: 1.0,
                    reason: "Force close (equity circuit breaker)".to_string(),
                    trigger_window_secs: 0,
                    trigger_imbalance: 0.0,
                    passive_book_qty: 0.0,
                };
                self.record_fill(&filled, &fake_signal, Some(pos.entry_price), Some(pnl), None, client_order_id, Some(pos.side), Some(total_fees))
                    .await;
                let _ = self.sync_event_tx.send(SyncEvent::PositionClosed);
                Ok(())
            }
            Err(e) => {
                error!("[executor] force-close order failed: {e}");
                Err(ExecutorError::OrderFailed(e.to_string()))
            }
        }
    }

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

    pub async fn current_position(&self) -> Option<crate::executor::position::Position> {
        self.positions.lock().await.current().cloned()
    }
}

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
