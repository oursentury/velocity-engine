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
mod provider;

use std::path::Path;
use std::sync::Arc;

use tokio::signal::ctrl_c;
use tokio::sync::{Mutex, broadcast};
use tracing::{error, info, warn};

use crate::engine::emitter::{
    DEFAULT_EXIT_WINDOW_SECS, DEFAULT_LOSS_COOLDOWN_SECS, DEFAULT_MAX_CONSOLIDATION_SECS,
    DEFAULT_PRIMARY_WINDOW_SECS, DEFAULT_THIN_NOTIONAL, DEFAULT_WALL_IMBALANCE_MULTIPLIER,
    EmitterConfig, Position as EmitterPosition, SignalEmitter,
};
use crate::engine::parser::{FlowParser, ParserConfig};
use crate::engine::types::{SignalType, StrategySignal};
use crate::executor::{Executor, ExecutorConfig};
use crate::provider::orderfeed::{BybitFeedConfig, MarketType};
use crate::provider::providerengine::{ProviderOutput, initialize};
use crate::provider::providertypes::{
    Exchange, MarketEvent, StreamTopic, SubscriptionRequest, Symbol,
};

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
const DEFAULT_WARMUP_SECONDS: usize = 30;

/// Default min hold seconds before exit conditions can fire.
const DEFAULT_MIN_HOLD_SECS: usize = 30;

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

    // ── Executor config (read early so we can use risk params in emitter) ──
    let exec_config = ExecutorConfig::from_env();

    // ── Engine setup ──────────────────────────────────────────────
    let parser_config = ParserConfig {
        window_durations: vec![5, 10, 20, 30, 60, 90, 120],
        dominance_threshold: DEFAULT_DOMINANCE_THRESHOLD,
        min_trades: DEFAULT_MIN_TRADES,
        min_window_qty: DEFAULT_MIN_WINDOW_QTY,
        symbol: Symbol::from(symbol.as_str()),
        exchange: Exchange::Bybit,
    };

    let emitter_config = EmitterConfig {
        liquidity_levels: DEFAULT_LIQUIDITY_LEVELS,
        primary_window_secs: DEFAULT_PRIMARY_WINDOW_SECS,
        exit_window_secs: DEFAULT_EXIT_WINDOW_SECS,
        book_thin_threshold: DEFAULT_BOOK_THIN_THRESHOLD,
        book_thick_threshold: DEFAULT_BOOK_THICK_THRESHOLD,
        entry_size_ratio: 0.25,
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
        take_profit_pct: 0.015,
        symbol: Symbol::from(symbol.as_str()),
        exchange: Exchange::Bybit,
    };

    let mut parser = FlowParser::new(parser_config);
    let mut emitter = SignalEmitter::new(emitter_config);

    // ── Executor setup ────────────────────────────────────────────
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
    let mut engine_rx = provider.subscribe();
    let mut sync_event_rx = sync_event_rx;

    info!("[main] engine and executor ready — watching for signals (Ctrl+C to exit)");

    loop {
        tokio::select! {
            output = engine_rx.recv() => {
                match output {
            Ok(data) => {
                process_event(&data, &mut parser, &mut emitter, &executor).await;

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
    provider.shutdown();
    info!("[main] shutdown complete");
    Ok(())
}

async fn process_event(
    output: &ProviderOutput,
    parser: &mut FlowParser,
    emitter: &mut SignalEmitter,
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

    if let Some(signal) = emitter.evaluate(parser.state(), parser.config()) {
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
