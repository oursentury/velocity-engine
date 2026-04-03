//! # `provider/providertypes.rs`
//!
//! Defines **all shared types** used across the provider layer.
//!
//! ## Architecture overview
//!
//! ```text
//!  Bybit WebSocket
//!       │
//!       ▼
//!  [orderfeed.rs]  ←── raw bytes
//!       │
//!       │  parses via bybit_raw::* structs (bottom of this file)
//!       │
//!       ▼
//!  MarketEvent      ←── canonical type; crosses into the engine
//!       │
//!  [engine/parser.rs]
//! ```
//!
//! Nothing above the `MarketEvent` boundary is visible to the engine.
//! All Bybit-specific wire shapes live in the `bybit_raw` submodule
//! and are converted to canonical types before leaving this layer.
//!
//! ## Required Cargo dependencies
//!
//! Add the following to your `Cargo.toml` before compiling:
//!
//! ```toml
//! [dependencies]
//! serde      = { version = "1", features = ["derive"] }
//! serde_json = "1"
//! tokio-tungstenite = { version = "0.21", features = ["native-tls"] }
//! tokio      = { version = "1", features = ["full"] }
//! ```
//!
//! The `derive` feature on `serde` is what enables `#[derive(Deserialize)]`.
//! Without it you will see: *"cannot find derive macro `Deserialize` in scope"*.

// ────────────────────────────────────────────────────────────────
//  Primitive type aliases
//
//  Using aliases keeps signatures readable and makes it easy to
//  swap the underlying representation later (e.g. Price → Decimal).
// ────────────────────────────────────────────────────────────────

/// A market price represented as a 64-bit float.
///
/// If sub-cent precision or exact decimal arithmetic is required
/// consider replacing this with `rust_decimal::Decimal`.
pub type Price = f64;

/// A quantity / size on a book level or in a trade.
pub type Qty = f64;

/// Unix timestamp in **milliseconds** as returned by Bybit.
pub type TsMs = u64;

/// Exchange-assigned monotonic sequence number used to order
/// incremental book updates and detect gaps.
pub type SeqNum = u64;

// ────────────────────────────────────────────────────────────────
//  Side
// ────────────────────────────────────────────────────────────────

/// Which side of the order book a trade or order belongs to.
///
/// For trades, `Side` always represents the **taker / aggressor**:
/// - `Buy`  → a market buy order lifted the ask (bullish pressure).
/// - `Sell` → a market sell order hit the bid  (bearish pressure).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Side {
    Buy,
    Sell,
}

impl Side {
    /// Returns the opposite side.
    ///
    /// ```
    /// assert_eq!(Side::Buy.opposite(), Side::Sell);
    /// ```
    pub fn opposite(self) -> Self {
        match self {
            Side::Buy => Side::Sell,
            Side::Sell => Side::Buy,
        }
    }
}

// ────────────────────────────────────────────────────────────────
//  Exchange
// ────────────────────────────────────────────────────────────────

/// Identifies the upstream exchange a message originated from.
///
/// Adding a new exchange later only requires a new variant here
/// and a matching provider implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Exchange {
    Bybit,
    // Future examples:
    // Binance,
    // OKX,
}

// ────────────────────────────────────────────────────────────────
//  Symbol
// ────────────────────────────────────────────────────────────────

/// A normalised trading pair symbol, always stored upper-case.
///
/// Wrapping `String` in a newtype prevents accidental mixing of
/// raw strings with symbol strings in function signatures.
///
/// # Example
/// ```
/// let s = Symbol::from("btcusdt");
/// assert_eq!(s.as_str(), "BTCUSDT");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Symbol(pub String);

impl Symbol {
    /// Borrows the inner string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for Symbol {
    /// Converts a `&str` to a `Symbol`, normalising to upper-case.
    fn from(s: &str) -> Self {
        Symbol(s.to_uppercase())
    }
}

impl From<String> for Symbol {
    fn from(s: String) -> Self {
        Symbol(s.to_uppercase())
    }
}

// ────────────────────────────────────────────────────────────────
//  Order-book types
// ────────────────────────────────────────────────────────────────

/// A single resting price level on the order book.
///
/// When used inside a [`BookDelta`], a level with `qty == 0.0`
/// signals that this price should be **removed** from the local
/// book entirely.
#[derive(Debug, Clone, Copy)]
pub struct BookLevel {
    /// The limit price of this level.
    pub price: Price,
    /// Total resting quantity at this price.
    /// Zero means the level has been fully consumed or cancelled.
    pub qty: Qty,
}

impl BookLevel {
    /// Returns `true` if this level is a deletion marker (`qty == 0`).
    #[inline]
    pub fn is_delete(&self) -> bool {
        self.qty == 0.0
    }
}

/// A complete snapshot of the order book at a point in time.
///
/// The engine receives this on initial subscription and again
/// whenever the provider detects a sequence-number gap and must
/// rebuild local state.
///
/// - `bids` are sorted **descending** by price (best bid first).
/// - `asks` are sorted **ascending**  by price (best ask first).
#[derive(Debug, Clone)]
pub struct BookSnapshot {
    /// Source exchange.
    pub exchange: Exchange,
    /// Trading pair.
    pub symbol: Symbol,
    /// Server-side timestamp in milliseconds.
    pub ts: TsMs,
    /// Sequence number of this snapshot.
    /// All subsequent deltas must have `prev_seq >= seq` to be valid.
    pub seq: SeqNum,
    /// Resting bids, best first.
    pub bids: Vec<BookLevel>,
    /// Resting asks, best first.
    pub asks: Vec<BookLevel>,
}

/// An incremental (delta) update to the local order book.
///
/// The engine must:
/// 1. Verify `delta.prev_seq == local_book.seq` before applying.
/// 2. For each level: upsert if `qty > 0`, remove if `qty == 0`.
/// 3. Emit [`ProviderError::SequenceGap`] and request a fresh
///    [`BookSnapshot`] if the check in step 1 fails.
#[derive(Debug, Clone)]
pub struct BookDelta {
    /// Source exchange.
    pub exchange: Exchange,
    /// Trading pair.
    pub symbol: Symbol,
    /// Server-side timestamp in milliseconds.
    pub ts: TsMs,
    /// The sequence number this delta is expected to follow.
    /// Must equal the `seq` of the last applied snapshot or delta.
    pub prev_seq: SeqNum,
    /// The new sequence number after this delta is applied.
    pub seq: SeqNum,
    /// Changed bid levels (upsert or delete).
    pub bids: Vec<BookLevel>,
    /// Changed ask levels (upsert or delete).
    pub asks: Vec<BookLevel>,
}

// ────────────────────────────────────────────────────────────────
//  Trade (public tape)
// ────────────────────────────────────────────────────────────────

/// A single trade from the public trade feed.
///
/// `side` is always the **taker / aggressor** side.  The engine
/// accumulates these over the strategy's flow window (20–50 s) to
/// measure persistent directional pressure.
#[derive(Debug, Clone)]
pub struct Trade {
    /// Source exchange.
    pub exchange: Exchange,
    /// Trading pair.
    pub symbol: Symbol,
    /// Time the trade was matched on the exchange, in milliseconds.
    pub ts: TsMs,
    /// Execution price.
    pub price: Price,
    /// Executed quantity.
    pub qty: Qty,
    /// Aggressor side.
    /// `Buy`  = a market buy walked up the ask side.
    /// `Sell` = a market sell walked down the bid side.
    pub side: Side,
    /// Exchange-assigned unique trade identifier.
    pub trade_id: String,
    /// Bybit marks unusually large prints as block trades.
    /// May be useful later as a signal filter.
    pub is_block_trade: bool,
}

// ────────────────────────────────────────────────────────────────
//  Unified market event  (the engine's only input from provider)
// ────────────────────────────────────────────────────────────────

/// Every message the provider can emit to the engine.
///
/// This is the single crossing point between the provider and
/// engine layers.  The engine matches on this enum; it never
/// imports anything from `bybit_raw`.
///
/// # Engine responsibilities per variant
///
/// | Variant            | Engine action                                      |
/// |--------------------|----------------------------------------------------|
/// | `BookSnapshot`     | Rebuild local book from scratch                    |
/// | `BookDelta`        | Apply incremental update; verify seq continuity    |
/// | `Trade`            | Append to flow window; run pressure check          |
/// | `Heartbeat`        | Reset the stale-feed watchdog timer                |
/// | `FeedReconnected`  | Mark local book stale; await next `BookSnapshot`  |
#[derive(Debug, Clone)]
pub enum MarketEvent {
    /// Full order-book reset.  Engine must discard local state.
    BookSnapshot(BookSnapshot),

    /// Incremental book update.  Apply in strict sequence order.
    BookDelta(BookDelta),

    /// One aggressor trade off the public tape.
    Trade(Trade),

    /// Keepalive from the exchange WebSocket server.
    Heartbeat {
        /// Which exchange sent the heartbeat.
        exchange: Exchange,
        /// Server-side timestamp in milliseconds.
        ts: TsMs,
    },

    /// The provider dropped and re-established a feed.
    ///
    /// The engine should treat its local book as stale until a
    /// new `BookSnapshot` is received for this symbol.
    FeedReconnected { exchange: Exchange, symbol: Symbol },
}

// ────────────────────────────────────────────────────────────────
//  Subscription / configuration types
// ────────────────────────────────────────────────────────────────

/// The number of price levels to subscribe to on the order-book channel.
///
/// Bybit V5 supports depths of 1, 50, 200, and 500.
/// For this strategy we want roughly the top 20 levels to measure
/// passive liquidity thinness; `L50` is a safe minimum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BookDepth {
    /// Top-of-book only (best bid / best ask).
    L1 = 1,
    /// Top 50 levels per side.  Recommended minimum for this strategy.
    L50 = 50,
    /// Top 200 levels per side.
    L200 = 200,
    /// Full 500-level snapshot.
    L500 = 500,
}

/// A data channel the provider should subscribe to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamTopic {
    /// Incremental order-book updates at the given depth.
    OrderBook(BookDepth),
    /// Public aggressor trade tape.
    PublicTrades,
    // Future examples:
    // Liquidations,
    // FundingRate,
    // Ticker,
}

/// A complete subscription request handed to a provider.
///
/// One request describes all topics for a single symbol on a
/// single exchange.  Create multiple requests for multi-symbol feeds.
#[derive(Debug, Clone)]
pub struct SubscriptionRequest {
    /// Which exchange to connect to.
    pub exchange: Exchange,
    /// Which trading pair to subscribe.
    pub symbol: Symbol,
    /// The data channels to subscribe to on that symbol.
    pub topics: Vec<StreamTopic>,
}

// ────────────────────────────────────────────────────────────────
//  Connection state
// ────────────────────────────────────────────────────────────────

/// Current state of the WebSocket connection for one provider.
///
/// The provider emits [`MarketEvent::FeedReconnected`] when it
/// transitions from `Reconnecting` back to `Connected`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectionStatus {
    /// TCP handshake in progress.
    Connecting,
    /// Feed is healthy and streaming.
    Connected,
    /// Connection was lost; retrying with exponential back-off.
    Reconnecting {
        /// How many consecutive failed attempts have occurred.
        attempt: u32,
    },
    /// Permanently closed (e.g. explicit shutdown).
    Disconnected,
}

// ────────────────────────────────────────────────────────────────
//  Error types
// ────────────────────────────────────────────────────────────────

/// All errors that can originate in the provider layer.
#[derive(Debug, Clone)]
pub enum ProviderError {
    /// WebSocket or TCP connection could not be established.
    /// The inner string contains the underlying error description.
    ConnectionFailed(String),

    /// An incoming WebSocket frame could not be deserialised.
    /// The inner string includes the raw payload fragment for debugging.
    ParseError(String),

    /// A book delta arrived out of order or after a gap.
    ///
    /// The provider must request a fresh [`BookSnapshot`] and emit
    /// [`MarketEvent::FeedReconnected`] so the engine knows to
    /// discard its stale local book.
    SequenceGap {
        /// The seq number the provider expected to see.
        expected: SeqNum,
        /// The seq number that was actually received.
        received: SeqNum,
    },

    /// The exchange rejected a subscription request.
    SubscriptionRejected {
        /// The topic string that was rejected (e.g. `"orderbook.50.BTCUSDT"`).
        topic: String,
        /// The rejection reason returned by the exchange.
        reason: String,
    },

    /// No message (including heartbeats) was received within the
    /// configured timeout window.  Treat as a dead connection.
    HeartbeatTimeout,
}

impl std::fmt::Display for ProviderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProviderError::ConnectionFailed(msg) => write!(f, "Connection failed: {msg}"),
            ProviderError::ParseError(msg) => write!(f, "Parse error: {msg}"),
            ProviderError::SequenceGap { expected, received } => {
                write!(f, "Sequence gap — expected {expected}, received {received}")
            }
            ProviderError::SubscriptionRejected { topic, reason } => {
                write!(f, "Subscription rejected for '{topic}': {reason}")
            }
            ProviderError::HeartbeatTimeout => write!(f, "Heartbeat timeout: feed is silent"),
        }
    }
}

impl std::error::Error for ProviderError {}

// ────────────────────────────────────────────────────────────────
//  Bybit raw wire types
//
//  These structs map 1-to-1 onto the Bybit V5 WebSocket JSON format
//  and are only used inside `orderfeed.rs` during parsing.
//
//  They are intentionally kept separate from the canonical types
//  above so the engine never depends on exchange-specific shapes.
//
//  The parser in `orderfeed.rs` converts these into `MarketEvent`
//  before forwarding to the engine channel.
// ────────────────────────────────────────────────────────────────
pub mod bybit_raw {
    //! Raw Bybit V5 WebSocket wire shapes.
    //!
    //! All fields use `snake_case` aliases where the Bybit JSON uses
    //! single-letter or camelCase keys.  Prices and quantities arrive
    //! as `String` and must be parsed to `f64` by the caller.
    //!
    //! Reference: <https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook>

    // serde::Deserialize is used to parse the incoming JSON frames.
    // The `derive` feature must be enabled in Cargo.toml:
    //   serde = { version = "1", features = ["derive"] }
    use serde::Deserialize;

    /// Top-level WebSocket envelope for every Bybit V5 public message.
    ///
    /// Bybit sends two distinct message shapes over the same socket:
    /// 1. **Data messages** — have `topic`, `type`, `ts`, and `data`.
    /// 2. **Op responses** — have `op`, `success`, and `ret_msg`.
    ///
    /// Both are captured here; fields absent in a given frame will be `None`.
    #[derive(Debug, Deserialize)]
    pub struct WsEnvelope<T> {
        /// Channel name, e.g. `"orderbook.50.BTCUSDT"` or `"publicTrade.BTCUSDT"`.
        /// Present on data messages; absent on op responses.
        pub topic: Option<String>,

        /// Message type within a data channel.
        /// `"snapshot"` = full reset, `"delta"` = incremental update.
        #[serde(rename = "type")]
        pub msg_type: Option<String>,

        /// Server-side timestamp in milliseconds.
        pub ts: Option<u64>,

        /// The payload.  Generic so the envelope can be reused for
        /// different channel types (`RawBook`, `Vec<RawTrade>`, etc.).
        pub data: Option<T>,

        // ── Op / subscription response fields ──────────────────────
        /// Operation name, e.g. `"subscribe"`, `"ping"`.
        pub op: Option<String>,

        /// `true` if the operation succeeded.
        pub success: Option<bool>,

        /// Human-readable result message from the exchange.
        pub ret_msg: Option<String>,
    }

    /// Payload for `orderbook.*` channel messages.
    ///
    /// Used for both `"snapshot"` and `"delta"` types.
    /// In a delta, levels with `qty == "0"` indicate deletions.
    #[derive(Debug, Deserialize)]
    pub struct RawBook {
        /// Symbol, e.g. `"BTCUSDT"`.
        #[serde(rename = "s")]
        pub symbol: String,

        /// Bid levels as `[price_string, qty_string]` pairs.
        /// Empty array means no bid-side changes in this delta.
        #[serde(rename = "b")]
        pub bids: Vec<[String; 2]>,

        /// Ask levels as `[price_string, qty_string]` pairs.
        #[serde(rename = "a")]
        pub asks: Vec<[String; 2]>,

        /// Update / sequence ID for this message.
        /// Used to verify delta continuity on the parser side.
        #[serde(rename = "u")]
        pub update_id: u64,

        /// Cross-sequence number (present in deeper book topics).
        /// Use this in preference to `update_id` when available.
        pub seq: Option<u64>,
    }

    /// A single trade entry within a `publicTrade.*` channel message.
    ///
    /// Bybit packs multiple trades into one frame; the parser receives
    /// `Vec<RawTrade>` as the `data` field of [`WsEnvelope`].
    #[derive(Debug, Deserialize)]
    pub struct RawTrade {
        /// Trade timestamp in milliseconds.
        #[serde(rename = "T")]
        pub ts: u64,

        /// Symbol, e.g. `"BTCUSDT"`.
        #[serde(rename = "s")]
        pub symbol: String,

        /// Taker side as a string: `"Buy"` or `"Sell"`.
        #[serde(rename = "S")]
        pub side: String,

        /// Executed quantity as a decimal string, e.g. `"0.012"`.
        #[serde(rename = "v")]
        pub qty: String,

        /// Execution price as a decimal string, e.g. `"67234.50"`.
        #[serde(rename = "p")]
        pub price: String,

        /// Exchange-assigned unique trade ID.
        #[serde(rename = "i")]
        pub trade_id: String,

        /// `true` if Bybit classified this as a block trade.
        #[serde(rename = "BT")]
        pub is_block_trade: bool,
    }
}
