# Velocity Engine

A real-time liquidity-walking trade signal generator with exchange execution. The engine watches for persistent aggressive order flow that threatens to consume thin passive liquidity, generates signals, and executes orders on Bybit.

## Architecture

```
Bybit WebSocket
      │
      ▼
[Provider Engine]
  ├─ BybitFeed (WebSocket client)
  ├─ OrderBook (local book state)
  └─ Broadcast bus (ProviderOutput events)
              │
      ┌────────┴────────┐
      ▼                 ▼
[Engine task]    [Executor task]
      │                 │
      ▼                 ▼
 [Parser]          [BybitClient]
  └─ Flow windows       └─ REST API
  └─ (5s–120s)         └─ Order execution
      │
      ▼
 [Emitter]
  └─ Entry/Exit signals
      │
      ▼
 [Executor]
  ├─ RiskManager (daily loss limits)
  ├─ PositionManager
  ├─ AccountState
  └─ TradeLogger → trades.jsonl
```

## Modules

| Module | File | Purpose |
|--------|------|---------|
| Provider | `src/provider/` | WebSocket feeds, order book state, bus distribution |
| Engine | `src/engine/` | Parsing, signal generation, strategy logic |
| Executor | `src/executor/` | Order execution, risk management, trade logging |

### Engine (`src/engine/`)

- **Parser** (`parser.rs`) — Accumulates trades into rolling flow windows (5s, 10s, 20s, 30s, 50s, 120s). Computes `net_imbalance`, `dominant_side`, and `buy/sell_qty` per window.
- **Emitter** (`emitter.rs`) — Evaluates entry/exit conditions. Emits `StrategySignal` with `Entry`, `Exit`, and `ScaleIn` types.
- **Types** (`types.rs`) — Shared signal types across engine and executor.

### Executor (`src/executor/`)

- **execbybit.rs** — Bybit V5 REST API client. Signs requests with HMAC-SHA256. Supports demo mode (simulated fills) and live trading.
- **account.rs** — Tracks balance, equity, unrealised/realised PnL, daily PnL, win rate, and session statistics.
- **position.rs** — Tracks open position state: direction, entry price, size, fees, unrealised PnL.
- **risk.rs** — Circuit breaker with configurable daily loss limits, max position size, max daily trades, and min equity.
- **logger.rs** — Writes completed trades to `trades.jsonl` in JSON-lines format.

### Observer (`src/observer/`)

Placeholder for the ML component. The observer provides exit suggestions and confidence adjustments. It is toggleable via `ExecutorConfig::observer_enabled`. When disabled or unavailable, the executor uses only rule-based exits.

## Strategy: Liquidity Walking

### Concept

The strategy captures medium-horizon price movements caused by market orders walking through thin passive liquidity.

### Entry Conditions (ALL must be met)

1. **Dominant flow detected** — A rolling window shows persistent aggressive pressure on one side (`|net_imbalance| ≥ 0.60`, configurable).
2. **Thin passive book** — The opposing side's top N levels (default: 20) contain less than `BOOK_THIN_THRESHOLD` (default: 0.5 base qty).
3. **Order-size safety** — Suggested order size `< BOOK_THIN_THRESHOLD * ENTRY_SIZE_RATIO` (default: 0.25×).

### Exit Conditions (ANY triggers exit)

1. **Liquidity thickening** — Passive side quantity rises above `BOOK_THICK_THRESHOLD` (default: 5.0).
2. **Momentum loss** — Dominance drops below threshold, or opposing side becomes dominant.
3. **Opposing side takes over** — A shorter window shows the other side now has dominance.

### Flow Window Granularities

| Window | Purpose |
|--------|---------|
| 5s | Ultra-short burst detection |
| 10s | Short-term momentum |
| 20s | Entry trigger window |
| 30s | Medium confirmation |
| 50s | Persistence confirmation |
| 120s | Trend context / stale filter |

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `TESTNET` | Use Bybit testnet | `false` |
| `SYMBOL` | Trading pair | `BTCUSDT` |
| `LOG_DIR` | Log output directory | `outputs` |
| `BYBIT_DEMO_KEY` | Testnet API key | (empty) |
| `BYBIT_DEMO_SECRET` | Testnet API secret | (empty) |
| `BYBIT_LIVE_KEY` | Mainnet API key | (empty) |
| `BYBIT_LIVE_SECRET` | Mainnet API secret | (empty) |

### Executor Configuration (`ExecutorConfig`)

```rust
pub struct ExecutorConfig {
    pub exchange: Exchange,              // Bybit for now
    pub symbol: Symbol,                 // e.g. BTCUSDT
    pub testnet: bool,                 // testnet vs mainnet
    pub api_key: String,               // from .env
    pub api_secret: String,            // from .env
    pub risk: RiskConfig,              // daily loss limits, etc.
    pub log_dir: String,              // output directory
    pub observer_enabled: bool,        // ML toggle
    pub max_order_qty: Qty,          // max order size (base)
    pub default_qty: Qty,             // fallback order size
}
```

### Risk Configuration (`RiskConfig`)

| Limit | Default | Description |
|-------|---------|-------------|
| `max_daily_loss` | −500 USDT | Stop if daily PnL drops below this |
| `max_daily_trades` | 20 | Max trades per UTC day |
| `max_position_size` | 1.0 BTC | Max open position size |
| `min_equity` | 100 USDT | Min equity before halting |
| `max_notional_per_trade` | 10,000 USDT | Max notional per order |
| `daily_loss_limit_active` | `true` | Toggle loss limits (disable in testing) |

## Running

```bash
# Testnet (signal-only, no real orders)
TESTNET=true cargo run

# Testnet with simulated fills (requires API keys)
TESTNET=true BYBIT_DEMO_KEY=xxx BYBIT_DEMO_SECRET=xxx cargo run

# Production
cargo run

# Custom symbol
SYMBOL=ETHUSDT cargo run
```

Without API keys, the executor runs in **signal-only mode** — signals are generated and logged but no real orders are placed.

## Trade Log Format

Trades are written to `<log_dir>/trades.jsonl` (one JSON object per line):

```json
{"client_order_id":"vel_abc123","symbol":"BTCUSDT","side":"Buy",
 "entry_price":65432.10,"exit_price":65610.50,"qty":0.01,
 "notional":654.32,"fee":0.33,"pnl":1.78,"is_win":true,
 "opened_at":1710000000,"closed_at":1710001200,
 "signal_type":"Entry","confidence":0.82,"reason":"Entry: BUY dominance…"}
```

## Future Enhancements

- [ ] ML observer for exit timing optimization (in `src/observer/`)
- [ ] User-data WebSocket for real-time fill events
- [ ] Multi-symbol correlation analysis
- [ ] Dynamic position sizing based on volatility
- [ ] Binance executor (`binance_exec.rs`)
- [ ] Dynamic stop-loss and take-profit from observer confidence

## Dependencies

- `tokio` — Async runtime
- `tokio-tungstenite` — WebSocket client (provider)
- `reqwest` — HTTP client (executor Bybit API)
- `hmac` / `sha2` / `base64` — Bybit API signing
- `serde` / `serde_json` — Serialization
- `tracing` / `tracing-subscriber` — Structured logging
- `futures-util` — Async utilities
- `url` — URL parsing
- `chrono` — Time handling
