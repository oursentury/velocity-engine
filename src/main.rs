//! # `main.rs`
//!
//! A.V.E. (Aggression Velocity Engine) — a liquidity-walking trade signal generator.
//!
//! ## Architecture
//!
//! ```text
//!  Bybit WebSocket
//!       │
//!       ▼
//!  [Provider Engine]
//!    ├─ BybitFeed (WebSocket client)
//!    ├─ OrderBook (local book state)
//!    └─ Broadcast bus (ProviderOutput events)
//!            │           │
//!            ▼           ▼
//!       [Engine task]  [Executor task]
//!            │
//!            ▼
//!     [Parser] ──── Flow windows (5s–120s)
//!            │
//!            ▼
//!      [Emitter] ──── Entry / Exit signals
//!            │
//!            ▼
//!      [Executor] ──── Order execution (Bybit)
//! ```
//!
//! ## Strategy overview
//!
//! The engine watches for **persistent aggressive buying or selling** over
//! configurable short windows (default: 10–30 s) while simultaneously
//! inspecting the passive liquidity ahead in the direction of pressure.
//!
//! A signal is emitted when:
//! - One side of aggressive flow is persistent and dominant.
//! - The passive book ahead is thin enough to be consumed quickly.
//! - Our order size won't immediately devour the thin liquidity.
//!
//! The engine holds as long as the dominant side has thin opposing
//! liquidity, and exits when:
//! - The passive liquidity thickens.
//! - The consistent burst window shows loss of momentum.
//! - The opposing side takes over.

mod engine;
mod executor;
mod provider;

use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
use tokio::signal::ctrl_c;
use tokio::sync::{Mutex, broadcast};
use tracing::{debug, error, info, warn};

use crate::engine::emitter::{
    DEFAULT_EXIT_WINDOW_SECS, DEFAULT_HARD_TP_PCT, DEFAULT_LOSS_COOLDOWN_SECS,
    DEFAULT_MAX_CONSOLIDATION_SECS, DEFAULT_PRIMARY_WINDOW_SECS, DEFAULT_THIN_NOTIONAL,
    DEFAULT_WALL_IMBALANCE_MULTIPLIER, EmitterConfig, Position as EmitterPosition, SignalEmitter,
};
use crate::engine::parser::{FlowParser, ParserConfig};
use crate::engine::types::{SignalType, StrategySignal};
use crate::executor::{Executor, ExecutorConfig};
use crate::provider::orderfeed::{BybitFeedConfig, MarketType};
use crate::provider::providerengine::{ProviderOutput, initialize};
use crate::provider::providertypes::{
    Exchange, MarketEvent, StreamTopic, SubscriptionRequest, Symbol,
};

/// Candle data for volatility model
#[derive(Clone)]
struct Candle {
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
    timestamp: u64,
}

impl Candle {
    fn new(timestamp: u64) -> Self {
        Self {
            open: 0.0,
            high: 0.0,
            low: f64::MAX,
            close: 0.0,
            volume: 0.0,
            timestamp,
        }
    }

    fn update(&mut self, price: f64, volume: f64) {
        if self.open == 0.0 {
            self.open = price;
        }
        self.high = self.high.max(price);
        self.low = self.low.min(price);
        self.close = price;
        self.volume += volume;
    }

    /// Returns realized volatility as percentage of price (high-low range / open)
    fn realized_volatility(&self) -> Option<f64> {
        if self.open > 0.0 && self.high > self.low {
            Some((self.high - self.low) / self.open * 100.0)
        } else {
            None
        }
    }
}

/// Prediction confidence category
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfidenceLevel {
    Low,    // conf < 0.3
    Medium, // 0.3 <= conf < 0.5
    High,   // conf >= 0.5
}

/// Stored prediction for accuracy tracking
#[derive(Debug, Clone)]
struct StoredPrediction {
    prob: f64,
    conf: f64,
    confidence_level: ConfidenceLevel,
    predicted_high_vol: bool, // true if prob >= 0.5
    candle_timestamp: u64,
    stored_at: std::time::Instant,
}

/// Accuracy tracking for each prediction category
#[derive(Debug, Clone, Default)]
struct PredictionAccuracy {
    total: u32,
    correct: u32,
    actual_high_vol_count: u32,
}

impl PredictionAccuracy {
    fn accuracy(&self) -> f64 {
        if self.total > 0 {
            self.correct as f64 / self.total as f64 * 100.0
        } else {
            0.0
        }
    }
}

/// Comprehensive accuracy tracking for model predictions
#[derive(Debug, Clone)]
struct AccuracyTracker {
    // Low confidence predictions (conf < 0.4)
    low_conf_high_vol: PredictionAccuracy, // predicted HIGH vol, low conf
    low_conf_low_vol: PredictionAccuracy,  // predicted LOW vol, low conf

    // Medium confidence predictions (0.4 <= conf < 0.6)
    med_conf_high_vol: PredictionAccuracy,
    med_conf_low_vol: PredictionAccuracy,

    // High confidence predictions (conf >= 0.6)
    high_conf_high_vol: PredictionAccuracy, // predicted HIGH vol, high conf
    high_conf_low_vol: PredictionAccuracy,  // predicted LOW vol, high conf (blocking)

    // Pending predictions awaiting candle completion
    pending_predictions: Vec<StoredPrediction>,
}

impl AccuracyTracker {
    fn new() -> Self {
        Self {
            low_conf_high_vol: PredictionAccuracy::default(),
            low_conf_low_vol: PredictionAccuracy::default(),
            med_conf_high_vol: PredictionAccuracy::default(),
            med_conf_low_vol: PredictionAccuracy::default(),
            high_conf_high_vol: PredictionAccuracy::default(),
            high_conf_low_vol: PredictionAccuracy::default(),
            pending_predictions: Vec::new(),
        }
    }

    fn record_prediction(&mut self, prob: f64, conf: f64, candle_timestamp: u64) {
        let predicted_high_vol = prob >= 0.5;
        let confidence_level = if conf < 0.3 {
            ConfidenceLevel::Low
        } else if conf < 0.5 {
            ConfidenceLevel::Medium
        } else {
            ConfidenceLevel::High
        };

        let prediction = StoredPrediction {
            prob,
            conf,
            confidence_level,
            predicted_high_vol,
            candle_timestamp,
            stored_at: std::time::Instant::now(),
        };

        self.pending_predictions.push(prediction);
    }

    fn evaluate_accuracy(&mut self, completed_candle: &Candle) {
        if let Some(actual_vol) = completed_candle.realized_volatility() {
            let actual_high_vol = actual_vol > 1.0; // >1% range = high vol

            // Drain matching predictions and evaluate them
            let matching: Vec<_> = self
                .pending_predictions
                .iter()
                .filter(|p| p.candle_timestamp == completed_candle.timestamp)
                .cloned()
                .collect();

            for pred in matching {
                // Find and update the correct accuracy bucket
                let (cl, phv) = (pred.confidence_level, pred.predicted_high_vol);
                let was_correct = pred.predicted_high_vol == actual_high_vol;

                let accuracy = match (cl, phv) {
                    (ConfidenceLevel::Low, true) => &mut self.low_conf_high_vol,
                    (ConfidenceLevel::Low, false) => &mut self.low_conf_low_vol,
                    (ConfidenceLevel::Medium, true) => &mut self.med_conf_high_vol,
                    (ConfidenceLevel::Medium, false) => &mut self.med_conf_low_vol,
                    (ConfidenceLevel::High, true) => &mut self.high_conf_high_vol,
                    (ConfidenceLevel::High, false) => &mut self.high_conf_low_vol,
                };

                accuracy.total += 1;
                if actual_high_vol {
                    accuracy.actual_high_vol_count += 1;
                }
                if was_correct {
                    accuracy.correct += 1;
                }

                debug!(
                    "[volatility] prediction eval: predicted={} actual={} (vol={:.2}%) correct={} conf={:.2}",
                    if pred.predicted_high_vol {
                        "HIGH"
                    } else {
                        "LOW"
                    },
                    if actual_high_vol { "HIGH" } else { "LOW" },
                    actual_vol,
                    was_correct,
                    pred.conf
                );
            }

            // Remove evaluated predictions
            self.pending_predictions
                .retain(|p| p.candle_timestamp != completed_candle.timestamp);
        }
    }

    fn get_accuracy(&self, cl: ConfidenceLevel, phv: bool) -> &PredictionAccuracy {
        match (cl, phv) {
            (ConfidenceLevel::Low, true) => &self.low_conf_high_vol,
            (ConfidenceLevel::Low, false) => &self.low_conf_low_vol,
            (ConfidenceLevel::Medium, true) => &self.med_conf_high_vol,
            (ConfidenceLevel::Medium, false) => &self.med_conf_low_vol,
            (ConfidenceLevel::High, true) => &self.high_conf_high_vol,
            (ConfidenceLevel::High, false) => &self.high_conf_low_vol,
        }
    }

    fn log_summary(&self) {
        info!("[volatility] === Prediction Accuracy Summary ===");

        info!("LOW CONF (< 0.5):");
        info!(
            "  HIGH vol: {}/{} correct ({:.1}%), actual_high={}",
            self.low_conf_high_vol.correct,
            self.low_conf_high_vol.total,
            self.low_conf_high_vol.accuracy(),
            self.low_conf_high_vol.actual_high_vol_count
        );
        info!(
            "  LOW vol:  {}/{} correct ({:.1}%), actual_high={}",
            self.low_conf_low_vol.correct,
            self.low_conf_low_vol.total,
            self.low_conf_low_vol.accuracy(),
            self.low_conf_low_vol.actual_high_vol_count
        );

        info!("MED CONF (0.5-0.7):");
        info!(
            "  HIGH vol: {}/{} correct ({:.1}%), actual_high={}",
            self.med_conf_high_vol.correct,
            self.med_conf_high_vol.total,
            self.med_conf_high_vol.accuracy(),
            self.med_conf_high_vol.actual_high_vol_count
        );
        info!(
            "  LOW vol:  {}/{} correct ({:.1}%), actual_high={}",
            self.med_conf_low_vol.correct,
            self.med_conf_low_vol.total,
            self.med_conf_low_vol.accuracy(),
            self.med_conf_low_vol.actual_high_vol_count
        );

        info!("HIGH CONF (>= 0.7):");
        info!(
            "  HIGH vol: {}/{} correct ({:.1}%), actual_high={}",
            self.high_conf_high_vol.correct,
            self.high_conf_high_vol.total,
            self.high_conf_high_vol.accuracy(),
            self.high_conf_high_vol.actual_high_vol_count
        );
        info!(
            "  LOW vol (BLOCKING): {}/{} correct ({:.1}%), actual_high={}",
            self.high_conf_low_vol.correct,
            self.high_conf_low_vol.total,
            self.high_conf_low_vol.accuracy(),
            self.high_conf_low_vol.actual_high_vol_count
        );
    }
}

/// Volatility observer: uses async Python subprocess for non-blocking predictions
struct VolatilityObserver {
    child: Option<tokio::process::Child>,
    last_result: Option<(bool, f64, f64)>,
    last_prediction_time: std::time::Instant,
    check_interval_secs: u64,
    initialized: bool,
    wrapper_path: std::path::PathBuf,
    /// Current candle being built (15-min periods)
    current_candle: Candle,
    candle_period_ms: u64, // 15 mins = 900,000 ms
    /// Completed candles for accuracy evaluation
    completed_candles: Vec<Candle>,
    /// Pending predictions awaiting candle completion
    pending_predictions: Vec<StoredPrediction>,
    /// Accuracy tracking
    accuracy_tracker: AccuracyTracker,
    /// Disable volatility blocking (for always-volatile symbols like TAC)
    disable_blocking: bool,
}

impl VolatilityObserver {
    fn new(manifest_dir: &std::path::Path) -> Self {
        let wrapper_path = manifest_dir.join("python/volatility_model/wrapper.py");
        // 15-minute candle period in milliseconds
        let candle_period_ms = 15 * 60 * 1000;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        let candle_start = (now / candle_period_ms) * candle_period_ms;

        Self {
            child: None,
            last_result: None,
            last_prediction_time: std::time::Instant::now(),
            check_interval_secs: 60,
            initialized: false,
            wrapper_path,
            current_candle: Candle::new(candle_start),
            candle_period_ms,
            completed_candles: Vec::with_capacity(100),
            pending_predictions: Vec::with_capacity(50),
            accuracy_tracker: AccuracyTracker::new(),
            disable_blocking: std::env::var("DISABLE_BLOCKING")
                .unwrap_or_else(|_| "false".to_string())
                .trim()
                .eq_ignore_ascii_case("true"),
        }
    }

    /// Initialize the Python process eagerly (call at startup)
    async fn init(&mut self) {
        info!("[volatility] initializing Python process...");
        let started = std::time::Instant::now();
        self.initialized = self.ensure_child().await;
        if self.initialized {
            info!("[volatility] ready after {:?}", started.elapsed());
        } else {
            warn!("[volatility] failed to initialize");
        }
    }

    async fn ensure_child(&mut self) -> bool {
        if self.child.is_some() {
            info!("[volatility] child already exists");
            return true;
        }

        info!("[volatility] spawning Python process (async)...");
        let mut child = tokio::process::Command::new("python")
            .arg("-u")
            .arg(&self.wrapper_path)
            .current_dir(std::env::current_dir().unwrap_or_default())
            .env(
                "PYTHONPATH",
                self.wrapper_path
                    .parent()
                    .unwrap_or(&std::path::PathBuf::from("."))
                    .to_string_lossy()
                    .as_ref(),
            )
            .env("PYTHONUNBUFFERED", "1")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .ok();

        if let Some(ref mut child) = child {
            use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

            // Wait for READY signal (model loaded and initialized)
            let mut reader = tokio::io::BufReader::new(child.stdout.as_mut().unwrap());
            let mut line = String::new();

            // 60s timeout for initial load (includes candle fetch)
            let timeout = tokio::time::timeout(
                std::time::Duration::from_secs(60),
                reader.read_line(&mut line),
            )
            .await;

            match timeout {
                Ok(Ok(bytes)) if bytes > 0 => {
                    let trimmed = line.trim();
                    debug!("[volatility] read from python: {:?}", trimmed);
                    if trimmed != "READY" {
                        warn!("[volatility] unexpected init response: {}", trimmed);
                        return false;
                    }
                    info!("[volatility] Python process ready");
                }
                Ok(Ok(_)) => {
                    warn!("[volatility] empty init response");
                    return false;
                }
                Ok(Err(e)) => {
                    warn!("[volatility] init read error: {}", e);
                    return false;
                }
                Err(_) => {
                    warn!("[volatility] init timeout (>60s)");
                    return false;
                }
            }

            // Now get initial prediction
            if let Err(e) = child.stdin.as_mut().unwrap().write_all(b"predict\n").await {
                warn!("[volatility] failed initial write: {}", e);
                return false;
            }
            if let Err(e) = child.stdin.as_mut().unwrap().flush().await {
                warn!("[volatility] failed initial flush: {}", e);
                return false;
            }

            let mut line = String::new();
            let timeout = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                reader.read_line(&mut line),
            )
            .await;

            match timeout {
                Ok(Ok(bytes)) if bytes > 0 => {
                    let parts: Vec<&str> = line.trim().split(',').collect();
                    if parts.len() == 2 {
                        if let (Ok(prob), Ok(conf)) =
                            (parts[0].parse::<f64>(), parts[1].parse::<f64>())
                        {
                            let should_block = prob < 0.5 && conf >= 0.5;
                            self.last_result = Some((should_block, prob, conf));
                            info!(
                                "[volatility] initial pred: prob={:.2} conf={:.2} -> block={}",
                                prob, conf, should_block
                            );
                        }
                    }
                }
                _ => {
                    warn!("[volatility] failed to read initial prediction");
                }
            }
        }

        self.child = child;
        self.initialized = self.child.is_some();
        self.initialized
    }

    async fn should_block_trades(&mut self) -> bool {
        if self.disable_blocking {
            return false;
        }

        if !self.initialized {
            debug!("[volatility] not initialized, allowing trades");
            return false;
        }

        if self.last_prediction_time.elapsed().as_secs() > self.check_interval_secs {
            debug!("[volatility] need refresh, calling refresh_prediction");
            self.refresh_prediction().await;
        } else {
            debug!("[volatility] using cached prediction");
        }

        if let Some((should_block, prob, conf)) = self.last_result {
            if should_block {
                info!("[volatility] BLOCKING - prob={:.2} conf={:.2}", prob, conf);
            } else {
                debug!("[volatility] allowing - prob={:.2} conf={:.2}", prob, conf);
            }
            return should_block;
        }

        debug!("[volatility] no prediction yet, defaulting to allow");
        false
    }

    async fn refresh_prediction(&mut self) {
        self.last_prediction_time = std::time::Instant::now();

        if let Some(ref mut child) = self.child {
            use tokio::io::AsyncWriteExt;
            if let Err(e) = child.stdin.as_mut().unwrap().write_all(b"predict\n").await {
                warn!("[volatility] failed to write to python: {}", e);
                return;
            }
            if let Err(e) = child.stdin.as_mut().unwrap().flush().await {
                warn!("[volatility] failed to flush: {}", e);
                return;
            }

            use tokio::io::AsyncBufReadExt;
            let mut reader = tokio::io::BufReader::new(child.stdout.as_mut().unwrap());
            let mut line = String::new();
            if let Ok(bytes) = reader.read_line(&mut line).await {
                if bytes > 0 {
                    let parts: Vec<&str> = line.trim().split(',').collect();
                    if parts.len() == 2 {
                        if let (Ok(prob), Ok(conf)) =
                            (parts[0].parse::<f64>(), parts[1].parse::<f64>())
                        {
                            let should_block = prob < 0.5 && conf >= 0.5;
                            self.last_result = Some((should_block, prob, conf));
                            info!(
                                "[volatility] pred: prob={:.2} conf={:.2} -> block={}",
                                prob, conf, should_block
                            );
                            return;
                        }
                    }
                }
            }
            warn!("[volatility] failed to read prediction");
        }
    }

    /// Update with a trade - aggregates into candle and refreshes prediction periodically
    async fn update_from_trade(&mut self, price: f64, volume: f64, trade_time_ms: u64) {
        if self.child.is_none() || volume <= 0.0 {
            return;
        }

        // Check if we need to refresh prediction
        let needs_refresh =
            self.last_prediction_time.elapsed().as_secs() >= self.check_interval_secs;

        // Check if candle period has changed (new candle)
        let current_period = trade_time_ms / self.candle_period_ms;
        let candle_period = self.current_candle.timestamp / self.candle_period_ms;
        let new_candle = current_period > candle_period;

        // Update current candle
        if new_candle {
            // Complete old candle and evaluate accuracy
            if self.current_candle.volume > 0.0 {
                self.accuracy_tracker
                    .evaluate_accuracy(&self.current_candle);
                self.completed_candles.push(self.current_candle.clone());

                // Keep only last 100 candles
                if self.completed_candles.len() > 100 {
                    self.completed_candles.remove(0);
                }

                // Log summary every 10 candles
                if self.completed_candles.len() % 10 == 0 {
                    self.accuracy_tracker.log_summary();
                }
            }

            // Start new candle
            let new_timestamp = current_period * self.candle_period_ms;
            self.current_candle = Candle::new(new_timestamp);
            debug!(
                "[volatility] new candle period started at {}",
                new_timestamp
            );
        }
        self.current_candle.update(price, volume);

        // Only refresh prediction when needed and we have candle data
        if (needs_refresh || new_candle) && self.current_candle.volume > 0.0 {
            self.send_candle_update().await;
        }
    }

    /// Send current candle to Python model and update prediction
    async fn send_candle_update(&mut self) {
        use tokio::io::AsyncWriteExt;

        let candle = &self.current_candle;

        let cmd = format!(
            "update {} {:.4} {:.4} {:.4} {:.4} {:.4}\n",
            candle.timestamp, candle.open, candle.high, candle.low, candle.close, candle.volume
        );

        if let Some(ref mut child) = self.child {
            if let Err(e) = child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(cmd.as_bytes())
                .await
            {
                warn!("[volatility] failed to send candle: {}", e);
                return;
            }
            if let Err(e) = child.stdin.as_mut().unwrap().flush().await {
                warn!("[volatility] failed to flush: {}", e);
                return;
            }

            // Read response
            use tokio::io::AsyncBufReadExt;
            let mut reader = tokio::io::BufReader::new(child.stdout.as_mut().unwrap());
            let mut line = String::new();
            if let Ok(bytes) = reader.read_line(&mut line).await {
                if bytes > 0 {
                    let parts: Vec<&str> = line.trim().split(',').collect();
                    if parts.len() == 2 {
                        if let (Ok(prob), Ok(conf)) =
                            (parts[0].parse::<f64>(), parts[1].parse::<f64>())
                        {
                            let should_block = prob < 0.5 && conf >= 0.5;
                            self.last_result = Some((should_block, prob, conf));
                            self.last_prediction_time = std::time::Instant::now();

                            // Record prediction for accuracy tracking
                            self.accuracy_tracker
                                .record_prediction(prob, conf, candle.timestamp);

                            debug!(
                                "[volatility] updated: prob={:.2} conf={:.2} block={}",
                                prob, conf, should_block
                            );
                        }
                    }
                }
            }
        }
    }

    async fn shutdown(&mut self) {
        if let Some(ref mut child) = self.child {
            use tokio::io::AsyncWriteExt;
            let _ = child.stdin.as_mut().unwrap().write_all(b"quit\n").await;
            let _ = child.stdin.as_mut().unwrap().flush().await;
            let _ = child.wait().await;
        }
    }
}

/// Default number of book levels for liquidity inspection.
const DEFAULT_LIQUIDITY_LEVELS: usize = 20;

/// Default flow dominance threshold [0.0, 1.0].
const DEFAULT_DOMINANCE_THRESHOLD: f64 = 0.60;

/// Default minimum trades per window before signaling.
const DEFAULT_MIN_TRADES: usize = 3;

/// Default minimum window quantity (base currency).
const DEFAULT_MIN_WINDOW_QTY: f64 = 0.001;

/// Default book thin threshold (base qty).
const DEFAULT_BOOK_THIN_THRESHOLD: f64 = 0.5;

/// Default book thick threshold (base qty).
const DEFAULT_BOOK_THICK_THRESHOLD: f64 = 5.0;

/// Default warmup trades before first signal.
const DEFAULT_WARMUP_TRADES: usize = 5;

/// Default warmup seconds before first signal.
const DEFAULT_WARMUP_SECONDS: usize = 60; // 3x scaling

/// Default min hold seconds before exit conditions can fire.
const DEFAULT_MIN_HOLD_SECS: usize = 90; // 3x scaling

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::current_dir().unwrap_or_default());
    dotenv::dotenv().ok();
    dotenv::from_filename(manifest_dir.join(".env")).ok();

    let testnet = std::env::var("TESTNET")
        .unwrap_or_else(|_| "false".to_string())
        .parse::<bool>()
        .unwrap_or(false);

    let symbol = std::env::var("SYMBOL").unwrap_or_else(|_| "SOLUSDT".to_string());
    let log_dir = std::env::var("LOG_DIR")
        .map(|d| format!("{}/{}", d, symbol.to_lowercase()))
        .unwrap_or_else(|_| format!("outputs/{}", symbol.to_lowercase()));

    info!(
        "A.V.E. starting | symbol={} testnet={} log_dir={}",
        symbol, testnet, log_dir
    );

    // ── Provider setup ────────────────────────────────────────────
    let feed_config = BybitFeedConfig {
        request: SubscriptionRequest {
            exchange: Exchange::Bybit,
            symbol: Symbol::from(symbol.as_str()),
            topics: vec![
                StreamTopic::OrderBook(provider::providertypes::BookDepth::L50),
                StreamTopic::PublicTrades,
            ],
        },
        market_type: MarketType::Linear,
        testnet,
    };

    let provider = initialize(vec![feed_config], Path::new(&log_dir)).await;

    // ── Executor config (read early so we can use risk params in emitter) ──
    let exec_config = ExecutorConfig::from_env();

    // ── Engine setup ──────────────────────────────────────────────
    let parser_config = ParserConfig {
        // 15s, 30s, 60s, 90s, 180s, 270s, 360s windows (3x scaling for 15-min candles)
        window_durations: vec![15, 30, 60, 90, 99, 190, 270, 360],
        dominance_threshold: DEFAULT_DOMINANCE_THRESHOLD,
        min_trades: DEFAULT_MIN_TRADES,
        min_window_qty: DEFAULT_MIN_WINDOW_QTY,
        symbol: Symbol::from(symbol.as_str()),
        exchange: Exchange::Bybit,
    };

    let entry_size_ratio = std::env::var("ENTRY_SIZE_RATIO")
        .unwrap_or_else(|_| "0.25".to_string())
        .parse::<f64>()
        .unwrap_or(0.25);

    let fixed_notional_size = std::env::var("NOTIONAL_SIZE")
        .unwrap_or_else(|_| "0".to_string())
        .parse::<f64>()
        .unwrap_or(0.0);

    let stop_loss_ticks: u32 = std::env::var("SL_TICKS")
        .unwrap_or_else(|_| "0".to_string())
        .parse::<u32>()
        .unwrap_or(0);

    let tick_size: f64 = std::env::var("TICK_SIZE")
        .unwrap_or_else(|_| "0.00001".to_string())
        .parse::<f64>()
        .unwrap_or(0.00001);

    info!(
        "[main] SL config: ticks={} tick_size={} stop_loss_pct={} (symbol={})",
        stop_loss_ticks, tick_size, exec_config.risk.stop_loss_pct, symbol
    );

    let emitter_config = EmitterConfig {
        liquidity_levels: DEFAULT_LIQUIDITY_LEVELS,
        primary_window_secs: DEFAULT_PRIMARY_WINDOW_SECS,
        exit_window_secs: DEFAULT_EXIT_WINDOW_SECS,
        book_thin_threshold: DEFAULT_BOOK_THIN_THRESHOLD,
        book_thick_threshold: DEFAULT_BOOK_THICK_THRESHOLD,
        entry_size_ratio,
        min_notional: 10.0,
        warmup_trades: DEFAULT_WARMUP_TRADES,
        warmup_seconds: DEFAULT_WARMUP_SECONDS,
        min_hold_secs: DEFAULT_MIN_HOLD_SECS,
        min_confidence: 0.80,
        loss_cooldown_secs: DEFAULT_LOSS_COOLDOWN_SECS,
        max_consolidation_secs: DEFAULT_MAX_CONSOLIDATION_SECS,
        dominance_threshold: DEFAULT_DOMINANCE_THRESHOLD,
        min_trades: DEFAULT_MIN_TRADES,
        min_window_qty: DEFAULT_MIN_WINDOW_QTY,
        num_windows: parser_config.window_durations.len(),
        thin_notional: DEFAULT_THIN_NOTIONAL,
        wall_imbalance_multiplier: DEFAULT_WALL_IMBALANCE_MULTIPLIER,
        stop_loss_pct: exec_config.risk.stop_loss_pct,
        stop_loss_ticks,
        tick_size,
        take_profit_pct: 0.015,
        hard_tp_pct: DEFAULT_HARD_TP_PCT,
        trailing_activation_pct: 0.005, // 0.5% profit before trailing activates
        trailing_distance_pct: 0.003,  // 0.3% trailing distance
        exit_imbalance_threshold: 0.75,
        symbol: Symbol::from(symbol.as_str()),
        exchange: Exchange::Bybit,
        fixed_notional_size,
    };

    let mut parser = FlowParser::new(parser_config);
    let mut emitter = SignalEmitter::new(emitter_config);
    info!("[main] initializing volatility observer...");
    let mut volatility_observer = VolatilityObserver::new(&manifest_dir);
    volatility_observer.init().await;
    info!("[main] volatility observer ready");

    // ── Executor setup ────────────────────────────────────────────
    info!("[main] initializing executor...");
    let (executor, sync_event_rx): (Option<Arc<Mutex<Executor>>>, _) =
        match Executor::new(exec_config.clone()).await {
            Ok(ex) => {
                let executor = Arc::new(Mutex::new(ex));
                let (
                    account,
                    positions,
                    client,
                    shutdown_flag,
                    symbol,
                    sync_interval,
                    sync_event_tx,
                ) = {
                    let guard = executor.lock().await;
                    (
                        Arc::clone(&guard.account),
                        Arc::clone(&guard.positions),
                        guard.client.clone(),
                        Arc::clone(&guard.shutdown_flag),
                        guard.config.symbol.clone(),
                        guard.config.sync_interval_secs,
                        guard.sync_event_tx.clone(),
                    )
                };
                let sync_event_rx = {
                    let guard = executor.lock().await;
                    guard.subscribe_sync_events()
                };
                Executor::start_background_sync(
                    account,
                    positions,
                    client,
                    shutdown_flag,
                    symbol,
                    sync_interval,
                    exec_config.risk.min_equity,
                    sync_event_tx,
                );
                info!("[main] executor initialised");
                (Some(executor), sync_event_rx)
            }
            Err(e) => {
                warn!("[main] executor init failed ({e}) — running in signal-only mode");
                (None, {
                    let (tx, rx) = tokio::sync::broadcast::channel(1);
                    drop(tx);
                    rx
                })
            }
        };

    // ── Restore positions on startup ─────────────────────────────────
    if let Some(ref exec) = executor {
        let ex = exec.lock().await;
        let positions = ex.positions.lock().await;
        if let Some(pos) = positions.current() {
            let emitter_pos = crate::engine::emitter::Position {
                side: pos.side,
                entry_price: pos.entry_price,
                quantity: pos.qty,
                fees: pos.fees,
                opened_at: std::time::Instant::now(),
            };
            emitter.restore_position(emitter_pos);
            info!(
                "[main] restored open position: {:?} {} @ {:.2}",
                pos.side, pos.qty, pos.entry_price
            );
        }
        drop(positions);
    }

    // ── Main loop ────────────────────────────────────────────────
    info!("[main] about to subscribe to provider...");
    let mut engine_rx = provider.subscribe();
    let mut sync_event_rx = sync_event_rx;
    info!("[main] subscribed, entering main loop...");

    // Volatility prediction refresh timer (every 60 seconds)
    let mut vol_refresh_interval = tokio::time::interval(tokio::time::Duration::from_secs(60));

    info!("[main] engine and executor ready — watching for signals (Ctrl+C to exit)");

    loop {
        tokio::select! {
            _ = vol_refresh_interval.tick() => {
                // Periodically refresh volatility prediction
                volatility_observer.refresh_prediction().await;
            }
            output = engine_rx.recv() => {
                match output {
            Ok(data) => {
                process_event(&data, &mut parser, &mut emitter, &mut volatility_observer, &executor).await;

                // Update reference price for demo mode fills
                if let Some(ref book) = data.book {
                    if let Some(mid) = book.mid_price {
                        if let Some(exec) = executor.as_ref() {
                            let ex = exec.lock().await;
                            ex.client.set_reference_price(mid);
                        }
                    }
                }
            }
                    Err(broadcast::error::RecvError::Lagged(n)) => {
                        warn!("[main] bus lag: skipped {} messages", n);
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        info!("[main] bus closed — provider shut down");
                        break;
                    }
                }
            }
            sync_event = sync_event_rx.recv() => {
                match sync_event {
                    Ok(crate::executor::clientexec::SyncEvent::PositionClosed) => {
                        info!("[main] externally closed position — resetting emitter");
                        emitter.acknowledge_exit();
                    }
                    Ok(crate::executor::clientexec::SyncEvent::CircuitBreakerTriggered) => {
                        info!("[main] circuit breaker triggered — attempting force close");
                        if let Some(exec) = executor.as_ref() {
                            let ex = exec.lock().await;
                            if let Err(e) = ex.force_close_all().await {
                                error!("[main] circuit breaker force-close failed: {e}");
                            }
                            // Get PNL for consolidation timer
                            if let Some(pnl) = ex.take_last_trade_pnl().await {
                                emitter.acknowledge_exit_with_pnl(pnl);
                            } else {
                                emitter.acknowledge_exit();
                            }
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {}
                    Err(broadcast::error::RecvError::Closed) => {}
                }
            }
            _ = ctrl_c() => {
                info!("[main] Ctrl+C received — shutting down gracefully");
                break;
            }
        }
    }

    info!("[main] main loop exited — flushing executor session log");
    if let Some(exec) = executor.as_ref() {
        let ex = exec.lock().await;
        ex.shutdown();
        ex.flush().await;
    }
    volatility_observer.shutdown().await;
    provider.shutdown();
    info!("[main] shutdown complete");
    Ok(())
}

async fn process_event(
    output: &ProviderOutput,
    parser: &mut FlowParser,
    emitter: &mut SignalEmitter,
    volatility_observer: &mut VolatilityObserver,
    executor: &Option<Arc<Mutex<Executor>>>,
) {
    // Handle feed reconnection - mark parser stale
    if matches!(output.event, MarketEvent::FeedReconnected { .. }) {
        parser.mark_stale();
        return;
    }

    // Handle snapshot after reconnection - mark parser fresh
    if matches!(output.event, MarketEvent::BookSnapshot { .. }) && parser.is_stale() {
        parser.mark_fresh();
    }

    parser.update(output);

    // Update volatility observer with trade data for candle aggregation
    // This keeps the prediction fresh with real market data
    if let MarketEvent::Trade(ref trade) = output.event {
        if trade.qty > 0.0 && trade.price > 0.0 {
            volatility_observer
                .update_from_trade(trade.price, trade.qty, trade.ts)
                .await;
        }
    }

    if let Some(signal) = emitter.evaluate(parser.state(), parser.config()) {
        // Block entries (not exits) when low volatility is predicted
        // Exits should always be allowed - we want to close positions
        if signal.signal_type == SignalType::Entry
            && volatility_observer.should_block_trades().await
        {
            debug!("[main] entry blocked by volatility filter");
            return;
        }
        info!(
            "[main] SIGNAL: {:?} side={:?} reason={:?}",
            signal.signal_type, signal.side, signal.reason
        );
        handle_signal(&signal);

        if let Some(exec) = executor {
            let ex = exec.lock().await;
            if let Err(e) = ex.handle_signal(&signal).await {
                tracing::error!("[main] executor error: {e}");
                // Reset emitter state on any failure to prevent getting stuck
                emitter.acknowledge_exit();
            } else {
                match signal.signal_type {
                    SignalType::Exit => {
                        // Get PNL for consolidation timer
                        if let Some(pnl) = ex.take_last_trade_pnl().await {
                            emitter.acknowledge_exit_with_pnl(pnl);
                        } else {
                            emitter.acknowledge_exit();
                        }
                    }
                    SignalType::Entry => {
                        if let Some(pos) = ex.current_position().await {
                            emitter.acknowledge_entry(EmitterPosition {
                                side: pos.side,
                                entry_price: pos.entry_price,
                                quantity: pos.qty,
                                opened_at: pos.opened_at,
                                fees: pos.fees,
                            });
                        }
                    }
                    SignalType::ScaleIn => {}
                }
            }
        }
    }
}

fn handle_signal(signal: &StrategySignal) {
    match signal.signal_type {
        SignalType::Entry => {
            info!(
                "[SIGNAL] ENTRY {} | qty={:.4} price={:.2} confidence={:.2} | {}",
                signal.side.debug_name(),
                signal.quantity,
                signal.entry_price.unwrap_or(0.0),
                signal.confidence,
                signal.reason
            );
        }
        SignalType::Exit => {
            info!(
                "[SIGNAL] EXIT  {} | qty={:.4} reason={}",
                signal.side.debug_name(),
                signal.quantity,
                signal.reason
            );
        }
        SignalType::ScaleIn => {
            info!(
                "[SIGNAL] SCALE-IN {} | qty={:.4} price={:.2}",
                signal.side.debug_name(),
                signal.quantity,
                signal.entry_price.unwrap_or(0.0),
            );
        }
    }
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
