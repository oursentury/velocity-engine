//! # `main.rs`
//!
//! Velocity Engine — a liquidity-walking trade signal generator.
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
mod observer;
mod provider;

use std::path::Path;
use std::sync::Arc;

use tokio::signal::ctrl_c;
use tokio::sync::{Mutex, broadcast};
use tracing::{info, warn};

use crate::engine::emitter::{EmitterConfig, Position as EmitterPosition, SignalEmitter};
use crate::engine::parser::{FlowParser, ParserConfig};
use crate::engine::types::{SignalType, StrategySignal};
use crate::executor::{Executor, ExecutorConfig};
use crate::provider::orderfeed::{BybitFeedConfig, MarketType};
use crate::provider::providerengine::{ProviderOutput, initialize};
use crate::provider::providertypes::{Exchange, StreamTopic, SubscriptionRequest, Symbol};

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
const DEFAULT_WARMUP_SECONDS: usize = 20;

/// Default min hold seconds before exit conditions can fire.
const DEFAULT_MIN_HOLD_SECS: usize = 60;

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

    let symbol = std::env::var("SYMBOL").unwrap_or_else(|_| "BTCUSDT".to_string());
    let log_dir = std::env::var("LOG_DIR").unwrap_or_else(|_| "outputs".to_string());

    info!(
        "velocity-engine starting | symbol={} testnet={} log_dir={}",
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

    // ── Engine setup ──────────────────────────────────────────────
    let parser_config = ParserConfig {
        window_durations: vec![15, 30, 60, 90, 150, 360],
        dominance_threshold: DEFAULT_DOMINANCE_THRESHOLD,
        min_trades: DEFAULT_MIN_TRADES,
        min_window_qty: DEFAULT_MIN_WINDOW_QTY,
        symbol: Symbol::from(symbol.as_str()),
        exchange: Exchange::Bybit,
    };

    let emitter_config = EmitterConfig {
        liquidity_levels: DEFAULT_LIQUIDITY_LEVELS,
        book_thin_threshold: DEFAULT_BOOK_THIN_THRESHOLD,
        book_thick_threshold: DEFAULT_BOOK_THICK_THRESHOLD,
        entry_size_ratio: 0.25,
        min_notional: 10.0,
        warmup_trades: DEFAULT_WARMUP_TRADES,
        warmup_seconds: DEFAULT_WARMUP_SECONDS,
        min_hold_secs: DEFAULT_MIN_HOLD_SECS,
        symbol: Symbol::from(symbol.as_str()),
        exchange: Exchange::Bybit,
    };

    let mut parser = FlowParser::new(parser_config);
    let mut emitter = SignalEmitter::new(emitter_config);

    // ── Executor setup ────────────────────────────────────────────
    let exec_config = ExecutorConfig::from_env();
    let executor = match Executor::new(exec_config.clone()).await {
        Ok(ex) => {
            let arc_mutex = Arc::new(Mutex::new(ex));
            let (account, positions, client, shutdown_flag, symbol, sync_interval) = {
                let guard = arc_mutex.lock().await;
                (
                    Arc::clone(&guard.account),
                    Arc::clone(&guard.positions),
                    guard.client.clone(),
                    Arc::clone(&guard.shutdown_flag),
                    guard.config.symbol.clone(),
                    guard.config.sync_interval_secs,
                )
            };
            Executor::start_background_sync(
                account, positions, client, shutdown_flag, symbol, sync_interval,
            );
            info!("[main] executor initialised");
            Arc::new(Mutex::new(Some(arc_mutex)))
        }
        Err(e) => {
            warn!("[main] executor init failed ({e}) — running in signal-only mode");
            Arc::new(Mutex::new(None))
        }
    };

    // ── Main loop ────────────────────────────────────────────────
    let mut engine_rx = provider.subscribe();

    info!("[main] engine and executor ready — watching for signals (Ctrl+C to exit)");

    loop {
        tokio::select! {
            output = engine_rx.recv() => {
                match output {
                    Ok(data) => {
                        process_event(&data, &mut parser, &mut emitter, &executor).await;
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
            _ = ctrl_c() => {
                info!("[main] Ctrl+C received — shutting down gracefully");
                break;
            }
        }
    }

    info!("[main] main loop exited — flushing executor session log");
    {
        let guard = executor.lock().await;
        if let Some(ref arc_mutex) = *guard {
            let mutex_arc = Arc::clone(arc_mutex);
            drop(guard);
            let mut ex = mutex_arc.lock().await;
            ex.shutdown();
            ex.flush().await;
        }
    }
    provider.shutdown();
    info!("[main] shutdown complete");
    Ok(())
}

async fn process_event(
    output: &ProviderOutput,
    parser: &mut FlowParser,
    emitter: &mut SignalEmitter,
    executor: &Arc<Mutex<Option<Arc<Mutex<Executor>>>>>,
) {
    parser.update(output);

    if let Some(signal) = emitter.evaluate(parser.state()) {
        handle_signal(&signal);

        let guard = executor.lock().await;
        if let Some(ref arc_mutex) = *guard {
            let mutex_arc = Arc::clone(arc_mutex);
            drop(guard);
            let mut ex = mutex_arc.lock().await;
            if let Err(e) = ex.handle_signal(&signal).await {
                tracing::error!("[main] executor error: {e}");
            } else {
                match signal.signal_type {
                    SignalType::Exit => emitter.acknowledge_exit(),
                    SignalType::Entry => {
                        if let Some(pos) = ex.current_position().await {
                            emitter.acknowledge_entry(EmitterPosition {
                                side: pos.side,
                                entry_price: pos.entry_price,
                                quantity: pos.qty,
                                opened_at: pos.opened_at,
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
