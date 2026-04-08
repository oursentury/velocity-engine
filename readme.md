# A.V.E. (Aggression Velocity Engine)

A real-time liquidity-walking trade signal generator with Bybit exchange execution. The engine watches for persistent aggressive order flow that threatens to consume thin passive liquidity, generates signals, and executes orders on Bybit.

## Architecture

```
Bybit WebSocket (SOLUSDT)
       │
       ▼
[Provider Engine]
  ├─ BybitFeed (WebSocket client)
  ├─ OrderBook (local book state)
  └─ Broadcast bus (ProviderOutput events)
               │
       ┌───────┴───────┐
       ▼               ▼
  [Engine task]    [Executor task]
       │               │
       ▼               ▼
  [Parser]        [BybitClient]
   └─ Flow windows   └─ REST API
   └─ (15s–360s)   └─ Order execution
       │
       ▼
  [Emitter]
   └─ Entry/Exit signals
       │
       ▼
[Volatility Filter] ─── Python ML model (Random Forest v2)
       │
       ▼
  [Executor]
   ├─ RiskManager (daily loss limits, stop-loss)
   ├─ PositionManager
   ├─ AccountState
   └─ TradeLogger → trades.jsonl
```

## Current Configuration

| Parameter | Value |
|-----------|-------|
| Symbol | SOLUSDT |
| Windows | 15s, 30s, 60s, 90s, 180s, 270s, 360s |
| Primary window | 90s |
| Min hold | 90s |
| Wall imbalance multiplier | 1.2x |
| Stop loss | 1% |
| Min equity | 50 USDT |
| Min confidence | 0.80 |
| Consolidation (loss cooldown) | 15s per loss, max 360s |
| Demo fills | Use live mid-price |

## Modules

| Module | File | Purpose |
|--------|------|---------|
| Provider | `src/provider/` | WebSocket feeds, order book state, bus distribution |
| Engine | `src/engine/` | Parsing, signal generation, strategy logic |
| Executor | `src/executor/` | Order execution, risk management, trade logging |
| Volatility | `python/volatility_model/` | ML model for volatility filtering |

### Engine (`src/engine/`)

- **Parser** (`parser.rs`) — Accumulates trades into rolling flow windows [15s, 30s, 60s, 90s, 180s, 270s, 360s]. Computes `net_imbalance`, `dominant_side`, and `buy/sell_qty` per window.
- **Emitter** (`emitter.rs`) — Evaluates entry/exit conditions. Emits `StrategySignal` with `Entry`, `Exit`, and `ScaleIn` types.
- **Types** (`types.rs`) — Shared signal types across engine and executor.

### Executor (`src/executor/`)

- **execbybit.rs** — Bybit V5 REST API client. Signs requests with HMAC-SHA256 (hex encoding). Supports demo mode (simulated fills using live mid-price) and live trading.
- **account.rs** — Tracks balance, equity, unrealised/realised PnL, daily stats, win/loss counts.
- **position.rs** — Tracks open position state: direction, entry price, size, fees, unrealised PnL.
- **risk.rs** — Circuit breaker with daily loss limits, max daily trades, min equity, and per-trade stop loss (1% default).
- **logger.rs** — Writes completed trades to `trades.jsonl` in JSON-lines format.

### Volatility Observer (`src/main.rs` - VolatilityObserver)

ML-based volatility filter using an async Python subprocess. Predicts whether the next hour will have high or low volatility using a **Random Forest model** trained on SOLUSDT 15-min candles.

**Blocking logic**: `probability < 0.5` AND `confidence >= 0.5` → block trades

**Model performance** (training accuracy):
- Overall blocking accuracy: 66.9% at 50% confidence
- Best threshold for blocking: 50% confidence

**Integration**:
- Python process spawns eagerly at startup with initial candle fetch
- Async I/O using tokio process management
- Model refreshes every 60 seconds with real market candles
- Model artifacts in `python/volatility_model/`

## Strategy: Liquidity Walking

### Concept

The strategy captures medium-horizon price movements caused by market orders walking through thin passive liquidity.

### Entry Conditions (ALL must be met)

1. **Dominant flow detected** — A rolling window shows persistent aggressive pressure on one side (`|net_imbalance| ≥ 0.60`).
2. **Wall imbalance > 1.2x** — Our side mid-book notional must be 1.2x larger than opposing side.
3. **Confidence ≥ 0.80** — Signal confidence computed from dominance, wall ratio, and supporting windows.
4. **Min hold** — At least 90 seconds must pass before exit is considered.
5. **Warmup** — At least 5 trades and 60 seconds elapsed before first signal.

### Exit Conditions (Tiered System)

**FAST EXIT (Early Reversal):**
- 90s window flips opposing with imbalance > 0.7
- **AND** wall deteriorated (opposing wall now bigger than ours, ratio < 1.0)

**FALLBACK EXIT (Confirmed Reversal):**
- Primary (360s) window flips opposing with strong imbalance
- **AND** wall significantly deteriorated (opposing wall 25% bigger than ours, ratio > 1.25)

**Always:**
- Stop loss at 1%
- Break-even check (PnL must exceed fees)
- Min hold of 90 seconds

### Consolidation Matrix

After a losing trade, the bot stays out for a cooldown period:

| Consecutive Losses | Cooldown |
|--------------------|----------|
| 1 | 15s |
| 2 | 30s |
| 3 | 45s |
| 4 | 60s |
| 5+ | 360s (capped) |

A winning trade resets the consecutive loss counter to 0.

Additionally:
- **Equity circuit breaker** — Force close if equity < 50 USDT

### Flow Window Granularities

| Window | Purpose |
|--------|---------|
| 15s | Ultra-short burst detection |
| 30s | Short-term momentum |
| 60s | Medium confirmation |
| 90s | Primary entry trigger / Fast exit canary |
| 180s | Medium confirmation |
| 270s | Trend context |
| 360s | Exit confirmation / Primary exit window |

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `TESTNET` | Use Bybit demo API | `false` |
| `SYMBOL` | Trading pair | `SOLUSDT` |
| `LOG_DIR` | Log output directory | `outputs` |
| `BYBIT_DEMO_KEY` | Demo API key | (empty) |
| `BYBIT_DEMO_SECRET` | Demo API secret | (empty) |
| `BYBIT_LIVE_KEY` | Mainnet API key | (empty) |
| `BYBIT_LIVE_SECRET` | Mainnet API secret | (empty) |

### Executor Configuration (`ExecutorConfig`)

```rust
pub struct ExecutorConfig {
    pub exchange: Exchange,              // Bybit
    pub symbol: Symbol,                  // e.g. SOLUSDT
    pub testnet: bool,                   // demo vs mainnet
    pub api_key: String,                 // from .env
    pub api_secret: String,              // from .env
    pub risk: RiskConfig,                // daily loss limits, stop-loss
    pub log_dir: String,                 // output directory
    pub observer_enabled: bool,           // ML volatility filter (enabled)
    pub max_order_qty: Qty,              // max order size
    pub default_qty: Qty,                // fallback order size
    pub sync_interval_secs: u64,          // position sync interval (5s)
}
```

### Risk Configuration (`RiskConfig`)

| Limit | Default | Description |
|-------|---------|-------------|
| `max_daily_loss` | −500 USDT | Stop if daily PnL drops below this |
| `max_daily_trades` | 20 | Max trades per UTC day |
| `min_equity` | 50 USDT | Min equity before halting |
| `stop_loss_pct` | 0.01 | Per-trade stop loss (1%) |
| `daily_loss_limit_active` | `true` | Toggle loss limits |

## Running

```bash
# Demo mode (simulated fills with live price)
TESTNET=true cargo run

# Demo mode with API keys
TESTNET=true BYBIT_DEMO_KEY=xxx BYBIT_DEMO_SECRET=xxx cargo run

# Production
cargo run

# Symbol selection (default: SOLUSDT)
SYMBOL=FARTCOINUSDT cargo run  # High volatility memecoin
SYMBOL=TACUSDT cargo run       # Medium-high volatility
SYMBOL=EULUSDT cargo run      # Medium volatility
SYMBOL=SOLUSDT cargo run      # Default
```

**Recommended symbols for volatility strategy:**
| Symbol | Volatility | Notes |
|--------|------------|-------|
| FARTCOINUSDT | High | Best for aggressive volatility capture |
| TACUSDT | Medium-High | Good balance |
| EULUSDT | Medium | More stable, fewer signals |
| SOLUSDT | Medium | Default, well-traded |

**Note:** Volatility model should be trained separately for each symbol. See `python/volatility_model/README.md`.

Without API keys, the executor runs in **signal-only mode** — signals are generated and logged but no orders are placed.

## Trade Log Format

Trades are written to `<log_dir>/trades.jsonl` (one JSON object per line):

```json
{"client_order_id":"vel_abc123","symbol":"SOLUSDT","side":"Buy",
 "entry_price":80.50,"exit_price":81.20,"qty":0.125,
 "notional":10.06,"fee":0.005,"pnl":0.087,"is_win":true,
 "opened_at":1710000000,"closed_at":1710001200,
 "signal_type":"Entry","confidence":0.92,"reason":"Entry: BUY dominance…"}
```

Sessions are written to `<log_dir>/sessions.jsonl`:

```json
{"date":"2026-04-03","realised_pnl":12.50,"fees":1.20,
 "trade_count":5,"wins":3,"losses":2,"best_trade":5.00,"worst_trade":-2.10,
 "starting_equity":100.0,"ending_equity":112.50}
```

## Reliability Fixes Applied

- **Lock ordering fix** — Circuit breaker uses async event to avoid deadlocks
- **TOCTOU fix** — Entry risk check now holds positions lock during check + execute
- **Division by zero guard** — `break_even_price()` handles zero qty
- **Exit side validation** — Logs warning if same-side fill detected during exit
- **Emitter reset on failure** — Any failed signal resets emitter to prevent stuck state
- **Consolidation matrix** — Avoids choppy markets after consecutive losses
- **Min confidence filter** — Only enters trades with ≥0.80 confidence
- **Opposing signal handling** — Opposing signals while in position are treated as exits
- **Volatility filter only blocks entries** — Exits always allowed
- **Tiered exit system** — Fast exit on 90s window + wall deterioration
- **Stop loss sent with entry order** — Exchange-level protection on disconnect
- **Reconnect warmup** — Waits for window refill after disconnect before signaling

## Known Limitations

- Demo mode uses simulated fills; real execution may differ
- No retry logic for transient API failures
- No multi-symbol support

## Dependencies

- `tokio` — Async runtime
- `tokio-tungstenite` — WebSocket client (provider)
- `reqwest` — HTTP client (executor Bybit API)
- `hmac` / `sha2` — Bybit API signing
- `serde` / `serde_json` — Serialization
- `tracing` / `tracing-subscriber` — Structured logging
- `futures-util` — Async utilities
- `url` — URL parsing
- `chrono` — Time handling
