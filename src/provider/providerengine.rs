//! # `provider/providerengine.rs`
//!
//! The **provider engine** is the single entry point for the entire
//! data pipeline.  Call [`initialize`] once at startup; everything
//! else runs as background Tokio tasks.
//!
//! ## Responsibilities
//!
//! | Concern              | How it is handled                                      |
//! |----------------------|--------------------------------------------------------|
//! | WebSocket feeds      | One [`BybitFeed`] task per symbol                      |
//! | Order-book state     | One [`OrderBook`] per symbol, updated per event        |
//! | Event enrichment     | Raw events wrapped in [`ProviderOutput`] with book metrics |
//! | Distribution         | `tokio::sync::broadcast` bus — multiple consumers      |
//! | Logging (stdout)     | `tracing` at INFO level — connection status, key events |
//! | Logging (file)       | `tracing` at DEBUG level → `outputs/provider.log`      |
//! | Graceful shutdown    | [`ProviderHandle::shutdown`] via `CancellationToken`   |
//! | Diagnostics          | [`ProviderHandle::stats`] returns live counters        |
//!
//! ## Bus design
//!
//! The bus is a `broadcast::Sender<Arc<ProviderOutput>>`.
//! Using `Arc` means the payload is allocated once and pointer-cloned
//! for each subscriber — no heap copy per consumer.
//!
//! ```text
//!  BybitFeed (task) ──mpsc──▶  ProviderEngine (task)
//!                                  │  applies BookSnapshot / BookDelta
//!                                  │  enriches with BookSummary
//!                                  ▼
//!                          broadcast::Sender<Arc<ProviderOutput>>
//!                         /                  \
//!                  Engine task          Executor task
//!                  (subscribe)          (subscribe)
//! ```
//!
//! A subscriber that falls too far behind receives
//! [`tokio::sync::broadcast::error::RecvError::Lagged`].  This is
//! intentional: it surfaces latency problems immediately rather than
//! silently processing stale data.
//!
//! ## Required Cargo dependencies
//!
//! ```toml
//! [dependencies]
//! tokio           = { version = "1",    features = ["full"] }
//! tokio-util      = { version = "0.7",  features = ["rt"] }
//! tracing         = "0.1"
//! tracing-subscriber = { version = "0.3", features = ["env-filter", "fmt"] }
//! tracing-appender   = "0.2"
//! serde           = { version = "1",    features = ["derive"] }
//! serde_json      = "1"
//! ```

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tokio::sync::{broadcast, mpsc};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};
use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::{EnvFilter, Layer, fmt, layer::SubscriberExt, util::SubscriberInitExt};

use super::orderbook::OrderBook;
use super::orderfeed::{BybitFeed, BybitFeedConfig};
use super::providertypes::{BookLevel, MarketEvent, Price, Qty, Side, TsMs};

// ────────────────────────────────────────────────────────────────
//  Bus constants
// ────────────────────────────────────────────────────────────────

/// Capacity of the internal `mpsc` channel from each feed task to the
/// engine coordinator.
///
/// Sized to absorb bursts during high-activity periods (e.g. a flash
/// crash generating many trades per millisecond) without back-pressure
/// stalling the WebSocket receive loop.
const INTERNAL_CHANNEL_CAPACITY: usize = 8_192;

/// Capacity of the outbound `broadcast` bus shared by all consumers.
///
/// Each consumer maintains its own read cursor.  A consumer that lags
/// more than `BUS_CAPACITY` events behind will receive a
/// `RecvError::Lagged(n)` — this is a deliberate signal that the
/// consumer is too slow.
///
/// 4 096 events ≈ several seconds of data at typical Bybit throughput
/// for a single instrument.
const BUS_CAPACITY: usize = 4_096;

/// Number of book levels used when pre-computing passive liquidity
/// metrics in [`BookSummary`].
///
/// The strategy watches the top ~20 levels; we compute 20 and 5 for
/// different granularities without scanning the whole book each time.
const SUMMARY_LEVELS: usize = 20;

// ────────────────────────────────────────────────────────────────
//  ProviderOutput  (what goes on the bus)
// ────────────────────────────────────────────────────────────────

/// The fully enriched payload published to every bus subscriber.
///
/// Wrapping the raw [`MarketEvent`] with a [`BookSummary`] means
/// consumers (engine, executor) **do not need their own order book**
/// for the basic strategy metrics — they read directly from the
/// pre-computed fields.
///
/// Sent as `Arc<ProviderOutput>` on the bus so the struct is
/// allocated once regardless of how many consumers are subscribed.
#[derive(Debug, Clone)]
pub struct ProviderOutput {
    /// The raw event that triggered this output.
    pub event: MarketEvent,

    /// Book state at the moment this event was processed.
    ///
    /// `None` only when `event` is [`MarketEvent::FeedReconnected`]
    /// (book is stale until the next snapshot arrives).
    pub book: Option<BookSummary>,

    /// Monotonic wall-clock timestamp captured when the event was
    /// received from the WebSocket.  Used to measure feed latency.
    pub received_at: Instant,
}

/// Pre-computed order-book metrics extracted after each update.
///
/// These are the fields the engine and executor will read on the
/// hot path, so computing them once here avoids repeated BTreeMap
/// traversals downstream.
#[derive(Debug, Clone)]
pub struct BookSummary {
    // ── Top-of-book ─────────────────────────────────────────────
    /// Best resting bid, or `None` if the bid side is empty.
    pub best_bid: Option<BookLevel>,
    /// Best resting ask, or `None` if the ask side is empty.
    pub best_ask: Option<BookLevel>,
    /// Arithmetic mid-price `(best_bid + best_ask) / 2`.
    pub mid_price: Option<Price>,
    /// Absolute spread `best_ask − best_bid`.
    pub spread: Option<Price>,

    // ── Passive liquidity ahead (strategy core inputs) ──────────
    /// Total resting **quantity** in the top `SUMMARY_LEVELS` asks
    /// (the wall a buyer must consume to move the price up).
    ///
    /// A small value indicates a **thin ask side** — bullish pressure
    /// can move the price quickly.
    pub passive_ask_qty: Qty,

    /// Total resting **quantity** in the top `SUMMARY_LEVELS` bids
    /// (the wall a seller must consume to move the price down).
    pub passive_bid_qty: Qty,

    /// Total resting **notional** (price × qty) in the top
    /// `SUMMARY_LEVELS` asks.
    ///
    /// Use notional for cross-symbol comparisons where raw qty is not
    /// comparable (e.g. BTC vs DOGE).
    pub passive_ask_notional: f64,

    /// Total resting notional in the top `SUMMARY_LEVELS` bids.
    pub passive_bid_notional: f64,

    // ── Metadata ─────────────────────────────────────────────────
    /// How many levels are used for the passive liquidity figures.
    /// Always equal to `SUMMARY_LEVELS` unless the book is shallower.
    pub levels_used: usize,

    /// Notional of the top 3 ask levels (immediate wall).
    pub top3_ask_notional: f64,

    /// Notional of the top 3 bid levels (immediate wall).
    pub top3_bid_notional: f64,

    /// Notional of mid-book asks (levels 10-20).
    pub mid_ask_notional: f64,

    /// Notional of mid-book bids (levels 10-20).
    pub mid_bid_notional: f64,

    /// Exchange-assigned sequence number of the book at this moment.
    pub seq: u64,
}

// ────────────────────────────────────────────────────────────────
//  ProviderStats  (live diagnostics)
// ────────────────────────────────────────────────────────────────

/// Running counters for the provider pipeline.
///
/// Accessible via [`ProviderHandle::stats`] for health-check endpoints
/// or periodic logging.  Protected by a `Mutex` for multi-threaded
/// read access; the engine coordinator is the only writer.
#[derive(Debug, Default, Clone)]
pub struct ProviderStats {
    /// Total [`ProviderOutput`] messages published to the bus.
    pub events_published: u64,
    /// Number of full book snapshots applied.
    pub book_snapshots: u64,
    /// Number of incremental book deltas applied.
    pub book_deltas: u64,
    /// Number of individual trades received.
    pub trades: u64,
    /// Number of feed reconnects (each implies a book reset).
    pub reconnects: u64,
    /// Number of sequence-gap errors detected.
    pub sequence_gaps: u64,
    /// Number of frames dropped due to a parse error.
    pub parse_errors: u64,
    /// Exchange timestamp of the most recently processed event.
    pub last_event_ts: Option<TsMs>,
    /// Number of times a bus consumer reported lagging.
    pub bus_lag_events: u64,
}

// ────────────────────────────────────────────────────────────────
//  ProviderHandle  (returned to the caller of `initialize`)
// ────────────────────────────────────────────────────────────────

/// A handle to the running provider pipeline.
///
/// Hold this in your top-level application struct.  Dropping it does
/// **not** automatically shut down the pipeline — call
/// [`shutdown`](ProviderHandle::shutdown) explicitly.
///
/// # Usage
/// ```rust
/// let handle = provider::initialize(configs, Path::new("outputs")).await?;
///
/// // Engine subscriber
/// let mut engine_rx = handle.subscribe();
///
/// // Executor subscriber — independent cursor, same bus
/// let mut executor_rx = handle.subscribe();
///
/// tokio::spawn(async move {
///     while let Ok(output) = engine_rx.recv().await {
///         engine.process(&output);
///     }
/// });
///
/// // On shutdown:
/// handle.shutdown();
/// ```
pub struct ProviderHandle {
    /// The broadcast bus sender.  Call `.subscribe()` on this to get
    /// a new receiver for any new consumer.
    bus_tx: broadcast::Sender<Arc<ProviderOutput>>,

    /// Signal used to request a graceful shutdown of all feed tasks
    /// and the coordinator task.
    cancel: CancellationToken,

    /// Live diagnostic counters for this provider session.
    stats: Arc<Mutex<ProviderStats>>,

    /// Keep the tracing file-appender worker alive for the process
    /// lifetime.  Dropping this flushes and closes the log file.
    _log_guard: WorkerGuard,
}

impl ProviderHandle {
    /// Create a new [`broadcast::Receiver`] subscribed to the bus.
    ///
    /// Each call returns an **independent** receiver with its own
    /// read cursor.  One receiver per consumer (engine, executor, etc).
    ///
    /// The receiver will return
    /// [`RecvError::Lagged`](tokio::sync::broadcast::error::RecvError::Lagged)
    /// if it falls more than `BUS_CAPACITY` messages behind.
    pub fn subscribe(&self) -> broadcast::Receiver<Arc<ProviderOutput>> {
        self.bus_tx.subscribe()
    }

    /// Request a graceful shutdown of all background tasks.
    ///
    /// Feed tasks and the coordinator will exit after processing any
    /// in-flight message.  The log file is flushed when the returned
    /// handle is dropped.
    pub fn shutdown(&self) {
        info!("[provider] shutdown requested");
        self.cancel.cancel();
    }

    /// Returns a shared reference to the live statistics counters.
    ///
    /// Lock the mutex for a snapshot:
    /// ```rust
    /// let snap = handle.stats().lock().unwrap().clone();
    /// println!("trades received: {}", snap.trades);
    /// ```
    pub fn stats(&self) -> Arc<Mutex<ProviderStats>> {
        Arc::clone(&self.stats)
    }

    /// Returns the number of active subscribers on the bus.
    ///
    /// A count of `0` means no consumers are reading; the engine and
    /// executor have both dropped their receivers.
    pub fn subscriber_count(&self) -> usize {
        self.bus_tx.receiver_count()
    }
}

// ────────────────────────────────────────────────────────────────
//  initialize  (public entry point)
// ────────────────────────────────────────────────────────────────

/// Start the provider pipeline.
///
/// This is the **sole public entry point** for the provider layer.
/// It performs the following in order:
///
/// 1. Sets up dual logging: `INFO` to stdout, `DEBUG` to
///    `<log_dir>/provider.log`.
/// 2. Creates the broadcast bus.
/// 3. For each `BybitFeedConfig`, spawns a [`BybitFeed`] task.
/// 4. Spawns one coordinator task that:
///    - Reads all feed events from an internal `mpsc`.
///    - Applies them to the appropriate `OrderBook`.
///    - Enriches each event with a [`BookSummary`].
///    - Publishes the result to the broadcast bus.
///    - Updates [`ProviderStats`] and emits structured log lines.
/// 5. Returns a [`ProviderHandle`] for subscribing and control.
///
/// # Arguments
///
/// - `configs` — one [`BybitFeedConfig`] per instrument to stream.
///   Pass at least one `OrderBook` depth topic and `PublicTrades`.
/// - `log_dir` — directory where `provider.log` will be written.
///   The directory is created if it does not exist.
///
/// # Panics
///
/// Panics if `configs` is empty (there is nothing to subscribe to)
/// or if the log directory cannot be created.
///
/// # Example
///
/// ```rust
/// use std::path::Path;
///
/// let configs = vec![
///     BybitFeedConfig {
///         request: SubscriptionRequest {
///             exchange: Exchange::Bybit,
///             symbol:   Symbol::from("BTCUSDT"),
///             topics:   vec![
///                 StreamTopic::OrderBook(BookDepth::L50),
///                 StreamTopic::PublicTrades,
///             ],
///         },
///         market_type: MarketType::Linear,
///         testnet: false,
///     },
/// ];
///
/// let handle = provider::initialize(configs, Path::new("outputs")).await;
/// let mut rx  = handle.subscribe();   // engine
/// let mut rx2 = handle.subscribe();   // executor
/// ```
pub async fn initialize(configs: Vec<BybitFeedConfig>, log_dir: &Path) -> ProviderHandle {
    assert!(
        !configs.is_empty(),
        "initialize: at least one feed config is required"
    );

    // ── 1. Set up logging ────────────────────────────────────────
    let (log_guard, bus_tx, cancel, stats) = setup_logging_and_bus(log_dir);

    info!(
        "[provider] initializing with {} symbol(s): {}",
        configs.len(),
        configs
            .iter()
            .map(|c| c.request.symbol.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );

    // ── 2. Shared internal channel ───────────────────────────────
    // All feed tasks write to the same mpsc; the coordinator reads
    // from it.  This serialises book updates onto a single task,
    // which keeps the OrderBook free of locking.
    let (event_tx, event_rx) = mpsc::channel::<MarketEvent>(INTERNAL_CHANNEL_CAPACITY);

    // ── 3. Spawn one BybitFeed task per config ───────────────────
    for config in configs {
        let feed_cancel = cancel.clone();
        let feed_tx = event_tx.clone();
        let symbol_name = config.request.symbol.as_str().to_string();

        info!(
            "[provider/{}] spawning feed ({:?}, testnet={})",
            symbol_name, config.market_type, config.testnet
        );

        tokio::spawn(async move {
            tokio::select! {
                // Run the feed until it exits on its own (only happens
                // if the engine channel closes).
                _ = BybitFeed::new(config, feed_tx).run() => {
                    info!("[provider/{}] feed task exited", symbol_name);
                }
                // Or stop when the shutdown signal fires.
                _ = feed_cancel.cancelled() => {
                    info!("[provider/{}] feed task cancelled", symbol_name);
                }
            }
        });
    }

    // Drop the extra sender so the coordinator task can detect when
    // all feed tasks have exited (mpsc closes when all senders drop).
    drop(event_tx);

    // ── 4. Spawn coordinator task ────────────────────────────────
    {
        let coord_cancel = cancel.clone();
        let coord_bus = bus_tx.clone();
        let coord_stats = Arc::clone(&stats);

        tokio::spawn(run_coordinator(
            event_rx,
            coord_bus,
            coord_stats,
            coord_cancel,
        ));
    }

    info!("[provider] pipeline started — bus capacity: {BUS_CAPACITY}");

    ProviderHandle {
        bus_tx,
        cancel,
        stats,
        _log_guard: log_guard,
    }
}

// ────────────────────────────────────────────────────────────────
//  Coordinator task
// ────────────────────────────────────────────────────────────────

/// The coordinator owns all [`OrderBook`] state and drives the bus.
///
/// Runs as a single Tokio task; sequential processing guarantees
/// books are updated in arrival order without any locking.
///
/// Exits when:
/// - The `cancel` token is triggered (graceful shutdown).
/// - All feed tasks have exited (their senders dropped, `event_rx`
///   returns `None`).
async fn run_coordinator(
    mut event_rx: mpsc::Receiver<MarketEvent>,
    bus_tx: broadcast::Sender<Arc<ProviderOutput>>,
    stats: Arc<Mutex<ProviderStats>>,
    cancel: CancellationToken,
) {
    // One OrderBook per symbol, keyed by the normalised symbol string.
    let mut books: HashMap<String, OrderBook> = HashMap::new();
    // Store latest book summary for periodic publishing
    let mut latest_summaries: HashMap<String, BookSummary> = HashMap::new();
    let mut warn_close: i32 = 0;
    let mut published: i32 = 0;

    // Book summary publish interval (5 minutes)
    let mut book_summary_interval = tokio::time::interval(tokio::time::Duration::from_secs(300));
    book_summary_interval.tick().await; // Skip first tick

    info!("[coordinator] started");

    loop {
        tokio::select! {
            // ── Graceful shutdown ────────────────────────────────
            _ = cancel.cancelled() => {
                info!("[coordinator] shutdown signal received — exiting");
                break;
            }

            // ── Publish book summary every 5 minutes ───────────
            _ = book_summary_interval.tick() => {
                for (symbol_key, summary) in latest_summaries.iter() {
                    let output = Arc::new(ProviderOutput {
                        event: MarketEvent::BookSnapshot(crate::provider::providertypes::BookSnapshot {
                            exchange: crate::provider::providertypes::Exchange::Bybit,
                            symbol: crate::provider::providertypes::Symbol::from(symbol_key.as_str()),
                            ts: std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap()
                                .as_millis() as u64,
                            seq: 0,
                            bids: vec![],
                            asks: vec![],
                        }),
                        book: Some(summary.clone()),
                        received_at: Instant::now(),
                    });
                    let _ = bus_tx.send(output);
                }
                debug!("[coordinator] published aggregated book summaries");
            }

            // ── Process next event from any feed ─────────────────
            maybe_event = event_rx.recv() => {
                let event = match maybe_event {
                    Some(e) => e,
                    // All senders dropped → all feed tasks have exited.
                    None => {
                        info!("[coordinator] all feed tasks have exited — stopping");
                        break;
                    }
                };

                let received_at = Instant::now();

                // Apply the event to the appropriate book and derive
                // the summary.  The book key is the symbol string.
                let (symbol_key, book_summary) =
                    apply_event_to_book(&event, &mut books, &stats);

                // Store latest summary for periodic publishing
                if let Some(summary) = &book_summary {
                    latest_summaries.insert(symbol_key.clone(), summary.clone());
                }

                // Log meaningful events at the right verbosity.
                log_event(&event, &book_summary, &symbol_key);

                // Build and publish the enriched output.
                let output = Arc::new(ProviderOutput {
                    event,
                    book: book_summary,
                    received_at,
                });

                match bus_tx.send(output) {
                    Ok(receivers) => {
                        published = published + 1;
                        if (published < 2) {
                            debug!(
                            "[coordinator/{}] has started publishing to {receivers} subscriber(s)",
                            symbol_key
                        );
                            }
                        if let Ok(mut s) = stats.lock() {
                            s.events_published += 1;
                        }
                    }
                    Err(_) => {
                        warn_close += 1;
                        // All receivers have been dropped.  The engine
                        // and executor are gone — nothing to publish to.
                        if warn_close <= 5 {
                        warn!("[coordinator] no active subscribers on bus — consider calling shutdown()");
                            }
                    }
                }
            }
        }
    }

    // Final stats summary written to both stdout and log file.
    if let Ok(s) = stats.lock() {
        info!(
            "[coordinator] session summary — \
             published={} snapshots={} deltas={} trades={} \
             reconnects={} gaps={} parse_errors={}",
            s.events_published,
            s.book_snapshots,
            s.book_deltas,
            s.trades,
            s.reconnects,
            s.sequence_gaps,
            s.parse_errors,
        );
    }
}

// ────────────────────────────────────────────────────────────────
//  Book application logic
// ────────────────────────────────────────────────────────────────

/// Apply `event` to the relevant [`OrderBook`] and return:
/// - The normalised symbol key string.
/// - A [`BookSummary`] computed after the update, or `None` if the
///   book is stale (e.g. after `FeedReconnected`).
///
/// This function is the **only place** books are mutated.
fn apply_event_to_book(
    event: &MarketEvent,
    books: &mut HashMap<String, OrderBook>,
    stats: &Arc<Mutex<ProviderStats>>,
) -> (String, Option<BookSummary>) {
    match event {
        // ── Full book reset ──────────────────────────────────────
        MarketEvent::BookSnapshot(snap) => {
            let key = snap.symbol.as_str().to_string();
            let book = books
                .entry(key.clone())
                .or_insert_with(|| OrderBook::new(snap.exchange, snap.symbol.clone()));

            book.apply_snapshot(snap.clone());

            if let Ok(mut s) = stats.lock() {
                s.book_snapshots += 1;
                s.last_event_ts = Some(snap.ts);
            }

            info!(
                "[book/{}] snapshot applied — seq={} bids={} asks={}",
                key,
                snap.seq,
                snap.bids.len(),
                snap.asks.len(),
            );

            (key.clone(), Some(build_summary(book)))
        }

        // ── Incremental update ───────────────────────────────────
        MarketEvent::BookDelta(delta) => {
            let key = delta.symbol.as_str().to_string();
            let book = books
                .entry(key.clone())
                .or_insert_with(|| OrderBook::new(delta.exchange, delta.symbol.clone()));

            match book.apply_delta(delta.clone()) {
                Ok(()) => {
                    if let Ok(mut s) = stats.lock() {
                        s.book_deltas += 1;
                        s.last_event_ts = Some(delta.ts);
                    }
                    (key, Some(build_summary(book)))
                }
                Err(e) => {
                    // Sequence gap: mark the book stale.  The feed will
                    // reconnect and send a fresh snapshot automatically.
                    warn!("[book/{}] {e} — marking book stale", key);
                    book.is_stale = true;
                    if let Ok(mut s) = stats.lock() {
                        s.sequence_gaps += 1;
                    }
                    (key, None)
                }
            }
        }

        // ── Trade ────────────────────────────────────────────────
        // Trades do not mutate the book, but we still attach the
        // current book summary so the engine can act immediately.
        MarketEvent::Trade(trade) => {
            let key = trade.symbol.as_str().to_string();
            let book = books.get(&key);

            if let Ok(mut s) = stats.lock() {
                s.trades += 1;
                s.last_event_ts = Some(trade.ts);
            }

            let summary = book.filter(|b| !b.is_stale).map(build_summary);

            (key, summary)
        }

        // ── Feed reconnected ─────────────────────────────────────
        // Mark the book stale immediately.  A snapshot will follow.
        MarketEvent::FeedReconnected { symbol, .. } => {
            let key = symbol.as_str().to_string();
            if let Some(book) = books.get_mut(&key) {
                book.is_stale = true;
            }
            if let Ok(mut s) = stats.lock() {
                s.reconnects += 1;
            }
            warn!("[book/{}] feed reconnected — book marked stale", key);
            (key, None) // No valid summary while stale
        }

        // ── Heartbeat ────────────────────────────────────────────
        // Not book-related; just update the last-seen timestamp.
        MarketEvent::Heartbeat { exchange, ts } => {
            let key = format!("{exchange:?}");
            if let Ok(mut s) = stats.lock() {
                s.last_event_ts = Some(*ts);
            }
            debug!("[heartbeat/{key}] ts={ts}");
            (key, None)
        }
    }
}

/// Build a [`BookSummary`] from the current state of `book`.
///
/// Reads top-`SUMMARY_LEVELS` levels on each side and computes all
/// pre-aggregated metrics.  Called after every book mutation so
/// downstream consumers never need to touch the `BTreeMap` directly.
fn build_summary(book: &OrderBook) -> BookSummary {
    let best_bid = book.best_bid();
    let best_ask = book.best_ask();
    let mid_price = book.mid_price();
    let spread = book.spread();

    // Passive qty and notional ahead of each aggressor direction.
    let passive_ask_qty = book.passive_liquidity_ahead(Side::Buy, SUMMARY_LEVELS);
    let passive_bid_qty = book.passive_liquidity_ahead(Side::Sell, SUMMARY_LEVELS);
    let passive_ask_notional = book.passive_notional_ahead(Side::Buy, SUMMARY_LEVELS);
    let passive_bid_notional = book.passive_notional_ahead(Side::Sell, SUMMARY_LEVELS);

    // How many levels were actually available (book may be shallower).
    let levels_used = book
        .top_levels(Side::Sell, SUMMARY_LEVELS)
        .len()
        .min(book.top_levels(Side::Buy, SUMMARY_LEVELS).len());

    // Top-3 notional (immediate wall, for entry thinness check).
    let top3_ask_levels = book.top_levels(Side::Sell, 3);
    let top3_bid_levels = book.top_levels(Side::Buy, 3);
    let top3_ask_notional = top3_ask_levels
        .iter()
        .map(|l| l.price * l.qty)
        .sum::<f64>();
    let top3_bid_notional = top3_bid_levels
        .iter()
        .map(|l| l.price * l.qty)
        .sum::<f64>();

    // Mid-book notional: all levels we receive (L50 = 50 levels)
    // This captures the full passive liquidity for wall imbalance check.
    let all_levels = SUMMARY_LEVELS.max(50);
    let ask_levels = book.top_levels(Side::Sell, all_levels);
    let bid_levels = book.top_levels(Side::Buy, all_levels);
    let mid_ask_notional: f64 = ask_levels
        .iter()
        .map(|l| l.price * l.qty)
        .sum();
    let mid_bid_notional: f64 = bid_levels
        .iter()
        .map(|l| l.price * l.qty)
        .sum();

    debug!(
        "[book_summary] mid_bid_notional=${:.0} mid_ask_notional=${:.0} (bid_levels={}, ask_levels={})",
        mid_bid_notional, mid_ask_notional, bid_levels.len(), ask_levels.len()
    );

    BookSummary {
        best_bid,
        best_ask,
        mid_price,
        spread,
        passive_ask_qty,
        passive_bid_qty,
        passive_ask_notional,
        passive_bid_notional,
        levels_used,
        top3_ask_notional,
        top3_bid_notional,
        mid_ask_notional,
        mid_bid_notional,
        seq: book.seq,
    }
}

// ────────────────────────────────────────────────────────────────
//  Event logging
// ────────────────────────────────────────────────────────────────

/// Emit structured log lines for an event at the appropriate level.
///
/// Verbosity policy:
///
/// | Event type           | Level | What is logged                                 |
/// |----------------------|-------|------------------------------------------------|
/// | `BookSnapshot`       | INFO  | Symbol, seq, level counts                      |
/// | `BookDelta`          | DEBUG | Symbol, seq delta, changed level counts        |
/// | `Trade`              | DEBUG | Symbol, side, price, qty; INFO for block trades |
/// | `FeedReconnected`    | WARN  | Symbol, reconnect notice                       |
/// | `Heartbeat`          | DEBUG | Exchange, timestamp                            |
fn log_event(event: &MarketEvent, summary: &Option<BookSummary>, key: &str) {
    match event {
        // Snapshots are always notable — log at INFO with book metrics.
        MarketEvent::BookSnapshot(snap) => {
            if let Some(s) = summary {
                info!(
                    "[snapshot/{key}] seq={} mid={:.2} spread={:.4} \
                     ask_qty={:.4} bid_qty={:.4}",
                    snap.seq,
                    s.mid_price.unwrap_or(0.0),
                    s.spread.unwrap_or(0.0),
                    s.passive_ask_qty,
                    s.passive_bid_qty,
                );
            }
        }

        // Deltas are high-frequency; DEBUG keeps the log readable.
        MarketEvent::BookDelta(delta) => {
            debug!(
                "[delta/{key}] seq={}->{} bids_changed={} asks_changed={}",
                delta.prev_seq,
                delta.seq,
                delta.bids.len(),
                delta.asks.len(),
            );
        }

        // Block trades get INFO; regular trades stay at DEBUG.
        MarketEvent::Trade(trade) => {
            let side_str = match trade.side {
                Side::Buy => "BUY ",
                Side::Sell => "SELL",
            };
            if trade.is_block_trade {
                info!(
                    "[trade/{key}] *** BLOCK *** {side_str} {} @ {} id={}",
                    trade.qty, trade.price, trade.trade_id
                );
            } else {
                debug!(
                    "[trade/{key}] {side_str} {} @ {} id={}",
                    trade.qty, trade.price, trade.trade_id
                );
            }
        }

        MarketEvent::FeedReconnected { symbol, .. } => {
            warn!(
                "[reconnect/{}] feed reconnected — awaiting snapshot",
                symbol.as_str()
            );
        }

        MarketEvent::Heartbeat { ts, .. } => {
            debug!("[heartbeat/{key}] ts={ts}");
        }
    }
}

// ────────────────────────────────────────────────────────────────
//  Logging setup
// ────────────────────────────────────────────────────────────────

/// Configure `tracing` with two output layers:
///
/// 1. **Stdout** — `INFO` and above, human-readable, coloured.
///    Shows connection status, snapshots, block trades, reconnects.
///
/// 2. **File** (`<log_dir>/provider.log`) — `DEBUG` and above,
///    full structured output including all deltas and regular trades.
///    Written via a background thread (non-blocking).
///
/// Returns the bus and control structures alongside the [`WorkerGuard`]
/// that must be held alive to ensure the file is flushed on exit.
///
/// # Panics
///
/// Panics if `log_dir` cannot be created or if a global subscriber is
/// already installed (i.e. `initialize` was called twice).
fn setup_logging_and_bus(
    log_dir: &Path,
) -> (
    WorkerGuard,
    broadcast::Sender<Arc<ProviderOutput>>,
    CancellationToken,
    Arc<Mutex<ProviderStats>>,
) {
    // Create the log directory if it does not exist.
    std::fs::create_dir_all(log_dir)
        .unwrap_or_else(|e| panic!("Cannot create log directory '{log_dir:?}': {e}"));

    // Non-blocking file appender — writes go to a background thread so
    // the coordinator task is never stalled by I/O.
    let file_appender = tracing_appender::rolling::never(log_dir, "provider.log");
    let (non_blocking, guard) = tracing_appender::non_blocking(file_appender);

    // File layer: only our app's DEBUG logs
    let file_layer = fmt::layer()
        .with_writer(non_blocking)
        .with_ansi(false)
        .with_target(true)
        .with_thread_ids(false)
        .with_filter(EnvFilter::new("aggression_velocity_engine=debug"));

    // Stdout layer: INFO and above, with ANSI colour for terminals.
    // Only show INFO from our crate, suppress noisy external crates.
    let stdout_layer = fmt::layer()
        .with_writer(std::io::stdout)
        .with_ansi(true)
        .with_target(false)
        .with_filter(EnvFilter::new("aggression_velocity_engine=info,provider=info,hyper_util=warn,tokio=warn,reqwest=warn"));

    // Install as the process-wide global subscriber.
    tracing_subscriber::registry()
        .with(file_layer)
        .with(stdout_layer)
        .init();

    // Broadcast bus and shared state.
    let (bus_tx, _) = broadcast::channel::<Arc<ProviderOutput>>(BUS_CAPACITY);
    let cancel = CancellationToken::new();
    let stats = Arc::new(Mutex::new(ProviderStats::default()));

    (guard, bus_tx, cancel, stats)
}
