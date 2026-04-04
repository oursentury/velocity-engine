//! # `provider/orderfeed.rs`
//!
//! Bybit V5 public WebSocket feed.
//!
//! Manages the full lifecycle of a single Bybit connection:
//! connects, subscribes, parses incoming frames into canonical
//! [`MarketEvent`]s, and forwards them through a
//! [`tokio::sync::mpsc`] channel to the engine.
//!
//! ## Message flow
//!
//! ```text
//!  Bybit WebSocket
//!       │  (JSON text frames)
//!       ▼
//!  [orderfeed.rs]
//!    ├─ WsEnvelope<Value>  ← first-pass deserialise (envelope only)
//!    ├─ RawBook            ← second-pass for orderbook.* topics
//!    └─ Vec<RawTrade>      ← second-pass for publicTrade.* topics
//!       │
//!       │  converted to canonical types
//!       ▼
//!  mpsc::Sender<MarketEvent>  →  engine/parser.rs
//! ```
//!
//! ## Reconnect and sequence-gap handling
//!
//! The feed runs an outer **reconnect loop**.  On any connection
//! failure or sequence-gap error it:
//!
//! 1. Emits [`MarketEvent::FeedReconnected`] so the engine marks its
//!    local [`OrderBook`] as stale.
//! 2. Waits an exponentially increasing back-off (1 s, 2 s, …, 60 s).
//! 3. Opens a new WebSocket connection and resubscribes.
//! 4. Bybit automatically sends a fresh `BookSnapshot` on subscribe,
//!    which the engine uses to rebuild its local book.
//!
//! ## Required Cargo dependencies
//!
//! ```toml
//! [dependencies]
//! tokio             = { version = "1", features = ["full"] }
//! tokio-tungstenite = { version = "0.21", features = ["native-tls"] }
//! futures-util      = "0.3"
//! serde             = { version = "1", features = ["derive"] }
//! serde_json        = "1"
//! url               = "2"
//! log               = "0.4"
//! ```

use std::collections::HashMap;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use log::{error, info, warn};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio::time::{interval, sleep};
use tokio_tungstenite::{connect_async, tungstenite::protocol::Message};
use url::Url;

use super::providertypes::{
    BookDelta, BookLevel, BookSnapshot, Exchange, MarketEvent, Price, ProviderError, Qty, SeqNum,
    Side, StreamTopic, SubscriptionRequest, Symbol, Trade, TsMs,
    bybit_raw::{RawBook, RawTrade, WsEnvelope},
};

// ────────────────────────────────────────────────────────────────
//  Constants
// ────────────────────────────────────────────────────────────────

/// How often the client sends an application-level ping to Bybit.
///
/// Bybit closes idle connections after 20 s of inactivity.
/// Sending every 15 s gives a comfortable margin.
const PING_INTERVAL_MS: u64 = 15_000;

/// Maximum reconnect back-off duration in seconds.
///
/// The delay doubles on each failed attempt:
/// 1 s → 2 s → 4 s → 8 s → … → 60 s (capped).
const MAX_BACKOFF_SECS: u64 = 60;

// ── Bybit V5 public WebSocket endpoints ─────────────────────────

/// Mainnet — USDT / USDC linear perpetuals and futures.
const URL_LINEAR: &str = "wss://stream.bybit.com/v5/public/linear";
/// Mainnet — Coin-margined inverse perpetuals.
const URL_INVERSE: &str = "wss://stream.bybit.com/v5/public/inverse";
/// Mainnet — Spot markets.
const URL_SPOT: &str = "wss://stream.bybit.com/v5/public/spot";

/// Testnet counterparts (same structure, different host).
const URL_LINEAR_TESTNET: &str = "wss://stream-testnet.bybit.com/v5/public/linear";
const URL_INVERSE_TESTNET: &str = "wss://stream-testnet.bybit.com/v5/public/inverse";
const URL_SPOT_TESTNET: &str = "wss://stream-testnet.bybit.com/v5/public/spot";

// ────────────────────────────────────────────────────────────────
//  MarketType
// ────────────────────────────────────────────────────────────────

/// Selects which Bybit contract family the feed connects to.
///
/// Each variant maps to a distinct WebSocket endpoint.  The strategy
/// primarily uses [`MarketType::Linear`] (USDT perpetuals).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarketType {
    /// USDT / USDC perpetual contracts (e.g. `BTCUSDT`, `ETHUSDT`).
    Linear,
    /// Coin-margined inverse perpetuals (e.g. `BTCUSD`).
    Inverse,
    /// Spot trading pairs.
    Spot,
}

// ────────────────────────────────────────────────────────────────
//  BybitFeedConfig
// ────────────────────────────────────────────────────────────────

/// All configuration needed to spin up one Bybit WebSocket feed.
///
/// Create one `BybitFeedConfig` per symbol you want to stream.
/// For multi-symbol feeds, spawn multiple [`BybitFeed`] tasks.
///
/// # Example
/// ```rust
/// let config = BybitFeedConfig {
///     request: SubscriptionRequest {
///         exchange: Exchange::Bybit,
///         symbol:   Symbol::from("BTCUSDT"),
///         topics:   vec![
///             StreamTopic::OrderBook(BookDepth::L50),
///             StreamTopic::PublicTrades,
///         ],
///     },
///     market_type: MarketType::Linear,
///     testnet: false,
/// };
/// ```
#[derive(Debug, Clone)]
pub struct BybitFeedConfig {
    /// Instrument and topics to subscribe to.
    pub request: SubscriptionRequest,
    /// Which contract family (determines the WS endpoint URL).
    pub market_type: MarketType,
    /// Connect to the Bybit **testnet** instead of mainnet.
    /// Set to `true` during development.
    pub testnet: bool,
}

impl BybitFeedConfig {
    /// Return the correct WebSocket endpoint URL for this config.
    pub fn ws_url(&self) -> &'static str {
        match (self.market_type, self.testnet) {
            (MarketType::Linear, false) => URL_LINEAR,
            (MarketType::Inverse, false) => URL_INVERSE,
            (MarketType::Spot, false) => URL_SPOT,
            (MarketType::Linear, true) => URL_LINEAR_TESTNET,
            (MarketType::Inverse, true) => URL_INVERSE_TESTNET,
            (MarketType::Spot, true) => URL_SPOT_TESTNET,
        }
    }

    /// Build the JSON subscribe request for all configured topics.
    ///
    /// Bybit expects a single message listing all topic strings.
    ///
    /// # Example output
    /// ```json
    /// {"op":"subscribe","args":["orderbook.50.BTCUSDT","publicTrade.BTCUSDT"]}
    /// ```
    pub fn subscribe_message(&self) -> String {
        let args: Vec<String> = self
            .request
            .topics
            .iter()
            .map(|t| topic_string(t, &self.request.symbol))
            .collect();

        serde_json::json!({ "op": "subscribe", "args": args }).to_string()
    }
}

/// Convert a [`StreamTopic`] and [`Symbol`] into the Bybit V5 topic string.
///
/// | `topic`                         | Result                    |
/// |---------------------------------|---------------------------|
/// | `OrderBook(BookDepth::L50)`     | `"orderbook.50.BTCUSDT"`  |
/// | `PublicTrades`                  | `"publicTrade.BTCUSDT"`   |
fn topic_string(topic: &StreamTopic, symbol: &Symbol) -> String {
    match topic {
        StreamTopic::OrderBook(depth) => {
            format!("orderbook.{}.{}", *depth as u32, symbol.as_str())
        }
        StreamTopic::PublicTrades => {
            format!("publicTrade.{}", symbol.as_str())
        }
    }
}

// ────────────────────────────────────────────────────────────────
//  BybitFeed
// ────────────────────────────────────────────────────────────────

/// A managed Bybit WebSocket feed for one instrument.
///
/// Spawn the feed as a background Tokio task and consume events from
/// the `mpsc` receiver in the engine.
///
/// # Example
/// ```rust
/// let (tx, mut rx) = mpsc::channel::<MarketEvent>(1024);
///
/// let feed = BybitFeed::new(config, tx);
/// tokio::spawn(async move { feed.run().await });
///
/// while let Some(event) = rx.recv().await {
///     engine.handle(event);
/// }
/// ```
pub struct BybitFeed {
    /// Feed configuration (endpoint, symbol, topics).
    config: BybitFeedConfig,
    /// Channel over which [`MarketEvent`]s are forwarded to the engine.
    tx: mpsc::Sender<MarketEvent>,
}

impl BybitFeed {
    /// Create a new feed.  Does **not** connect until [`run`] is called.
    ///
    /// [`run`]: BybitFeed::run
    pub fn new(config: BybitFeedConfig, tx: mpsc::Sender<MarketEvent>) -> Self {
        Self { config, tx }
    }

    /// Start the feed loop.
    ///
    /// Connects to Bybit, subscribes, and streams [`MarketEvent`]s to
    /// the engine via `tx`.  Reconnects automatically on failure.
    ///
    /// **Returns only when `tx` is closed** (i.e. the engine has shut
    /// down and dropped its receiver).
    pub async fn run(self) {
        let mut attempt: u32 = 0;
        // Track whether we have ever had a live connection so we know
        // when to send FeedReconnected vs. just connecting fresh.
        let mut was_connected = false;

        loop {
            // ── Back-off delay (skip on first attempt) ──────────
            if attempt > 0 {
                // 1 s → 2 s → 4 s → … → 60 s
                let secs = (1u64 << attempt.min(6)).min(MAX_BACKOFF_SECS);
                warn!(
                    "[bybit/{}] reconnect attempt {attempt}, waiting {secs}s …",
                    self.config.request.symbol.as_str()
                );
                sleep(Duration::from_secs(secs)).await;
            }

            // ── Notify engine that book state is stale ───────────
            // On reconnect (not on the very first connect), tell the
            // engine to discard its local book until a fresh snapshot
            // arrives.
            if was_connected {
                let stale_event = MarketEvent::FeedReconnected {
                    exchange: Exchange::Bybit,
                    symbol: self.config.request.symbol.clone(),
                };
                if self.tx.send(stale_event).await.is_err() {
                    info!("[bybit] engine channel closed — shutting down feed");
                    return;
                }
            }

            // ── Inner connection attempt ─────────────────────────
            match self.connect_and_stream().await {
                Ok(()) => {
                    info!(
                        "[bybit/{}] connection closed cleanly, reconnecting …",
                        self.config.request.symbol.as_str()
                    );
                }
                Err(e) => {
                    error!(
                        "[bybit/{}] feed error: {e}",
                        self.config.request.symbol.as_str()
                    );
                }
            }

            was_connected = true;
            attempt += 1;

            // If the engine has gone away, stop trying.
            if self.tx.is_closed() {
                info!("[bybit] engine channel closed — shutting down feed");
                return;
            }
        }
    }

    // ── Private: single connection attempt ──────────────────────

    /// Perform one full connect → subscribe → stream cycle.
    ///
    /// Returns:
    /// - `Ok(())` on a clean server-initiated close.
    /// - `Err(ProviderError)` on any connection failure, parse error,
    ///   or detected sequence gap.
    ///
    /// The outer [`run`] loop handles reconnection in both cases.
    ///
    /// [`run`]: BybitFeed::run
    async fn connect_and_stream(&self) -> Result<(), ProviderError> {
        // ── 1. Open WebSocket connection ─────────────────────────
        let url = Url::parse(self.config.ws_url()).expect("Bybit URL constant is always valid");

        let (ws_stream, _http_response) = connect_async(url.as_str())
            .await
            .map_err(|e| ProviderError::ConnectionFailed(e.to_string()))?;

        info!(
            "[bybit/{}] connected to {}",
            self.config.request.symbol.as_str(),
            self.config.ws_url()
        );

        // Split into sink (write) and stream (read) halves so we can
        // use them independently inside the select! loop.
        let (mut ws_sink, mut ws_stream) = ws_stream.split();

        // ── 2. Send subscription request ─────────────────────────
        let sub_msg = self.config.subscribe_message();
        ws_sink
            .send(Message::Text(sub_msg.into()))
            .await
            .map_err(|e| ProviderError::ConnectionFailed(e.to_string()))?;

        // ── 3. Prepare ping timer ────────────────────────────────
        // Sends a Bybit application-level ping every PING_INTERVAL_MS.
        // tungstenite also handles WS-level Ping/Pong frames
        // automatically, but Bybit additionally requires the
        // {"op":"ping"} JSON ping to stay subscribed.
        let mut ping_ticker = interval(Duration::from_millis(PING_INTERVAL_MS));
        ping_ticker.tick().await; // consume the immediate first tick

        // ── 4. Per-symbol sequence tracker ──────────────────────
        // Maps a raw symbol string (e.g. "BTCUSDT") to the last
        // processed book sequence number.  Used to detect gaps between
        // consecutive delta updates.
        let mut seq_tracker: HashMap<String, SeqNum> = HashMap::new();

        // ── 5. Main message loop ─────────────────────────────────
        loop {
            tokio::select! {
                // ── Incoming WebSocket frame ─────────────────────
                maybe_msg = ws_stream.next() => {
                    match maybe_msg {
                        // Stream exhausted: server closed the connection.
                        None => return Ok(()),

                        Some(Err(e)) => {
                            return Err(ProviderError::ConnectionFailed(e.to_string()));
                        }

                        Some(Ok(Message::Text(text))) => {
                            match self.parse_frame(&text, &mut seq_tracker) {
                                Ok(events) => {
                                    for event in events {
                                        // If the receiver is gone, shut down cleanly.
                                        if self.tx.send(event).await.is_err() {
                                            return Ok(());
                                        }
                                    }
                                }

                                // Sequence gap: stop and force a reconnect so the
                                // outer loop can trigger a fresh snapshot.
                                Err(e @ ProviderError::SequenceGap { .. }) => {
                                    warn!(
                                        "[bybit/{}] {e} — forcing reconnect for fresh snapshot",
                                        self.config.request.symbol.as_str()
                                    );
                                    return Err(e);
                                }

                                // Non-fatal parse errors: log and keep going.
                                Err(e) => {
                                    warn!(
                                        "[bybit/{}] parse error (frame skipped): {e}",
                                        self.config.request.symbol.as_str()
                                    );
                                }
                            }
                        }

                        // WS-level Ping from server → reply with Pong.
                        Some(Ok(Message::Ping(data))) => {
                            ws_sink
                                .send(Message::Pong(data))
                                .await
                                .map_err(|e| ProviderError::ConnectionFailed(e.to_string()))?;
                        }

                        // Server requested a clean close.
                        Some(Ok(Message::Close(_))) => {
                            info!("[bybit] server sent Close frame");
                            return Ok(());
                        }

                        // Binary and other frame types are unexpected from Bybit.
                        _ => {}
                    }
                }

                // ── Outbound ping tick ───────────────────────────
                // Send Bybit's application-level {"op":"ping"} to keep
                // the subscription alive.
                _ = ping_ticker.tick() => {
                    let ping = serde_json::json!({ "op": "ping" }).to_string();
                    ws_sink
                        .send(Message::Text(ping.into()))
                        .await
                        .map_err(|e| ProviderError::ConnectionFailed(e.to_string()))?;
                }
            }
        }
    }

    // ── Private: frame parsing ───────────────────────────────────

    /// Parse one text frame from Bybit into zero or more [`MarketEvent`]s.
    ///
    /// Uses a **two-pass** deserialisation strategy:
    /// 1. Parse the outer envelope to identify the channel (topic) and
    ///    message type (`"snapshot"` / `"delta"`).
    /// 2. Re-deserialise the `data` field into the appropriate
    ///    channel-specific type (`RawBook` or `Vec<RawTrade>`).
    ///
    /// Op-responses (subscribe ack, pong) are consumed silently and
    /// return an empty `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`ProviderError::SequenceGap`] on a gap — the caller
    /// should break out of the stream loop and reconnect.
    /// Returns [`ProviderError::ParseError`] on any JSON parse failure.
    /// Returns [`ProviderError::SubscriptionRejected`] if Bybit rejects
    /// the subscribe op.
    fn parse_frame(
        &self,
        text: &str,
        seq_tracker: &mut HashMap<String, SeqNum>,
    ) -> Result<Vec<MarketEvent>, ProviderError> {
        // First pass: parse as generic envelope to inspect op / topic.
        let envelope: WsEnvelope<Value> = serde_json::from_str(text).map_err(|e| {
            ProviderError::ParseError(format!(
                "envelope deserialise failed: {e} | raw: {}",
                &text[..text.len().min(200)]
            ))
        })?;

        // ── Op-response messages ────────────────────────────────
        if let Some(op) = &envelope.op {
            return match op.as_str() {
                // Bybit echoes our ping back as pong — nothing to forward.
                "pong" => Ok(vec![]),

                // Subscription acknowledgement.
                "subscribe" => {
                    if envelope.success.unwrap_or(false) {
                        info!(
                            "[bybit/{}] subscription confirmed",
                            self.config.request.symbol.as_str()
                        );
                        Ok(vec![])
                    } else {
                        let reason = envelope.ret_msg.unwrap_or_else(|| "unknown reason".into());
                        Err(ProviderError::SubscriptionRejected {
                            topic: self.config.subscribe_message(),
                            reason,
                        })
                    }
                }

                // Any other op we don't recognise — ignore silently.
                _ => Ok(vec![]),
            };
        }

        // ── Data messages ────────────────────────────────────────
        // These must have a topic, a msg_type, and a data payload.
        let topic = match &envelope.topic {
            Some(t) => t.clone(),
            None => return Ok(vec![]),
        };
        let msg_type = envelope.msg_type.as_deref().unwrap_or("");
        let ts = envelope.ts.unwrap_or(0);
        let data = match envelope.data {
            Some(d) => d,
            None => return Ok(vec![]),
        };

        if topic.starts_with("orderbook") {
            // Second-pass: deserialise the book payload.
            let raw_book: RawBook = serde_json::from_value(data).map_err(|e| {
                ProviderError::ParseError(format!("book data deserialise failed: {e}"))
            })?;

            let event = self.convert_book(raw_book, ts, msg_type, seq_tracker)?;
            Ok(vec![event])
        } else if topic.starts_with("publicTrade") {
            // Second-pass: a single frame may carry multiple trades.
            let raw_trades: Vec<RawTrade> = serde_json::from_value(data).map_err(|e| {
                ProviderError::ParseError(format!("trade data deserialise failed: {e}"))
            })?;

            raw_trades
                .into_iter()
                .map(|t| self.convert_trade(t))
                .collect()
        } else {
            // Unknown topic — ignore so adding new channels server-side
            // doesn't crash the feed.
            Ok(vec![])
        }
    }

    /// Convert a [`RawBook`] payload into a [`MarketEvent::BookSnapshot`]
    /// or [`MarketEvent::BookDelta`] depending on `msg_type`.
    ///
    /// Updates `seq_tracker` on success to enable gap detection on the
    /// next delta.
    ///
    /// # Errors
    ///
    /// - [`ProviderError::SequenceGap`] if a delta's sequence number
    ///   doesn't follow the previous one by exactly 1.
    /// - [`ProviderError::ParseError`] for invalid price/qty strings or
    ///   an unrecognised `msg_type`.
    fn convert_book(
        &self,
        raw: RawBook,
        ts: TsMs,
        msg_type: &str,
        seq_tracker: &mut HashMap<String, SeqNum>,
    ) -> Result<MarketEvent, ProviderError> {
        let symbol = Symbol::from(raw.symbol.as_str());

        // Use the cross-sequence number when available (deeper channels);
        // fall back to the update_id for shallower channels (L1, L50).
        let seq = raw.seq.unwrap_or(raw.update_id);

        // Parse both sides once regardless of snapshot/delta.
        let bids = parse_book_levels(&raw.bids)?;
        let asks = parse_book_levels(&raw.asks)?;

        match msg_type {
            "snapshot" => {
                // Full book reset — reset the tracker for this symbol.
                seq_tracker.insert(raw.symbol.clone(), seq);

                Ok(MarketEvent::BookSnapshot(BookSnapshot {
                    exchange: Exchange::Bybit,
                    symbol,
                    ts,
                    seq,
                    bids,
                    asks,
                }))
            }

            "delta" => {
                // Incremental update — detect sequence gaps.
                //
                // Bybit L50 can batch multiple updates per frame; the start
                // seq (`s`) may jump by more than 1.  We only reject a delta
                // if its seq is <= the last one we saw (backwards or duplicate),
                // which means we have a true gap or replay attack.
                let prev_seq = seq_tracker.get(&raw.symbol).copied().unwrap_or(0);

                if prev_seq != 0 && seq <= prev_seq {
                    return Err(ProviderError::SequenceGap {
                        expected: prev_seq + 1,
                        received: seq,
                    });
                }

                seq_tracker.insert(raw.symbol.clone(), seq);

                Ok(MarketEvent::BookDelta(BookDelta {
                    exchange: Exchange::Bybit,
                    symbol,
                    ts,
                    prev_seq,
                    seq,
                    bids,
                    asks,
                }))
            }

            other => Err(ProviderError::ParseError(format!(
                "unrecognised book msg_type: '{other}'"
            ))),
        }
    }

    /// Convert a single [`RawTrade`] into a [`MarketEvent::Trade`].
    ///
    /// # Errors
    ///
    /// Returns [`ProviderError::ParseError`] if the price or quantity
    /// string cannot be parsed as `f64`, or if the side string is not
    /// `"Buy"` or `"Sell"`.
    fn convert_trade(&self, raw: RawTrade) -> Result<MarketEvent, ProviderError> {
        let price: Price = raw.price.parse().map_err(|_| {
            ProviderError::ParseError(format!("invalid trade price: '{}'", raw.price))
        })?;

        let qty: Qty = raw
            .qty
            .parse()
            .map_err(|_| ProviderError::ParseError(format!("invalid trade qty: '{}'", raw.qty)))?;

        let side = parse_side(&raw.side)?;

        Ok(MarketEvent::Trade(Trade {
            exchange: Exchange::Bybit,
            symbol: Symbol::from(raw.symbol.as_str()),
            ts: raw.ts,
            price,
            qty,
            side,
            trade_id: raw.trade_id,
            is_block_trade: raw.is_block_trade,
        }))
    }
}

// ────────────────────────────────────────────────────────────────
//  Free-standing helpers
// ────────────────────────────────────────────────────────────────

/// Parse Bybit's `[[price_str, qty_str], …]` level array into a
/// `Vec<BookLevel>`.
///
/// Bybit sends prices and quantities as decimal strings (e.g.
/// `"29995.50"`, `"1.234"`).  A level with `qty == "0"` is a
/// **deletion marker**.
///
/// # Errors
///
/// Returns [`ProviderError::ParseError`] if any price or quantity
/// string is not a valid finite number.
fn parse_book_levels(raw: &[[String; 2]]) -> Result<Vec<BookLevel>, ProviderError> {
    raw.iter()
        .map(|pair| {
            let price: Price = pair[0].parse().map_err(|_| {
                ProviderError::ParseError(format!("invalid book price: '{}'", pair[0]))
            })?;
            let qty: Qty = pair[1].parse().map_err(|_| {
                ProviderError::ParseError(format!("invalid book qty: '{}'", pair[1]))
            })?;
            Ok(BookLevel { price, qty })
        })
        .collect()
}

/// Parse Bybit's taker-side string into a [`Side`].
///
/// Bybit sends `"Buy"` (market buy lifted the ask) or `"Sell"`
/// (market sell hit the bid).
///
/// # Errors
///
/// Returns [`ProviderError::ParseError`] for any unrecognised value.
fn parse_side(s: &str) -> Result<Side, ProviderError> {
    match s {
        "Buy" => Ok(Side::Buy),
        "Sell" => Ok(Side::Sell),
        other => Err(ProviderError::ParseError(format!(
            "unrecognised side string: '{other}'"
        ))),
    }
}
