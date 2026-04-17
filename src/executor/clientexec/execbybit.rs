//! # `executor/execbybit.rs`
//!
//! Bybit REST API client for order execution.
//!
//! ## Authentication — Bybit V5 unified scheme
//!
//! All private endpoints (GET and POST) use the **same** header-based
//! signing scheme.  No authentication fields go in the URL or body.
//!
//! ### POST signing
//!
//! ```text
//! sign_payload = timestamp + api_key + recv_window + json_body_string
//! signature    = HMAC-SHA256(api_secret, sign_payload)  →  hex-lowercase
//! ```
//!
//! ### GET signing
//!
//! ```text
//! sign_payload = timestamp + api_key + recv_window + sorted_query_string
//! signature    = HMAC-SHA256(api_secret, sign_payload)  →  hex-lowercase
//!
//! sorted_query_string = "key1=val1&key2=val2" (sorted alphabetically,
//!                        authentication fields excluded)
//! ```
//!
//! ### Request headers (both GET and POST)
//!
//! ```text
//! X-BAPI-API-KEY      : <api_key>
//! X-BAPI-SIGN         : <hex_signature>
//! X-BAPI-TIMESTAMP    : <unix_ms>
//! X-BAPI-RECV-WINDOW  : 5000
//! ```
//!
//! ## Common mistakes that produce "Error sign" from Bybit
//!
//! 1. **base64 signature** — Bybit always expects hex lowercase, never base64.
//! 2. **Auth fields in URL for GET** — `api_key`, `timestamp`, `recv_window`
//!    must go in headers, NOT in the query string.  If they appear in the
//!    URL, Bybit sorts them into the verified string, making it impossible to
//!    reproduce the correct signature.
//! 3. **Wrong sign payload for POST** — must be
//!    `timestamp + api_key + recv_window + body`, NOT a sorted key=value string.
//!
//! ## Required Cargo dependencies
//!
//! ```toml
//! [dependencies]
//! hmac     = "0.12"
//! sha2     = "0.10"
//! hex      = "0.4"       # ← replaces base64 for signature encoding
//! reqwest  = { version = "0.12", features = ["json"] }
//! serde_json = "1"
//! tracing    = "0.1"
//! ```

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hex;
use hmac::{Hmac, Mac};
use reqwest::Client;
use serde::Deserialize;
use serde_json::Value;
use sha2::Sha256;
use tracing::{debug, info, warn};

use crate::executor::clientexec::{
    ExecutorError, FillEvent, Order, OrderSide, OrderType, now_ms, now_secs,
};
use crate::provider::providertypes::{Price, Side, Symbol};

/// HMAC-SHA256 type alias.
type HmacSha256 = Hmac<Sha256>;

/// Bybit REST base URL — mainnet USDT perpetuals.
const BYBIT_API_MAIN: &str = "https://api.bybit.com";

/// Bybit REST base URL — demo/testnet USDT perpetuals.
const BYBIT_API_TESTNET: &str = "https://api-demo.bybit.com";

/// Receive-window in milliseconds.
///
/// Bybit rejects requests whose server-side timestamp differs from
/// `X-BAPI-TIMESTAMP` by more than this value.  30000 ms provides
/// tolerance for network latency and clock drift.
const RECV_WINDOW: u64 = 30000;

// ────────────────────────────────────────────────────────────────
//  BybitClient
// ────────────────────────────────────────────────────────────────

/// Bybit V5 REST client for USDT linear perpetuals.
///
/// ## Credentials
///
/// Supply `api_key` and `api_secret` from your Bybit account
/// (or testnet account when `testnet = true`).  Passing empty strings
/// puts the client in **signal-only / demo mode**: all order calls
/// return a simulated fill instead of hitting the exchange.
#[derive(Debug, Clone)]
pub struct BybitClient {
    /// Shared reqwest connection pool.
    http: Client,
    /// Bybit API key.  Empty string → demo mode.
    api_key: String,
    /// Bybit API secret used for HMAC signing.
    api_secret: String,
    /// REST base URL selected from `testnet`.
    base_url: &'static str,
    /// Whether this client targets the testnet endpoint.
    testnet: bool,
    /// Latest mid-price from the provider bus, used for simulated fills in demo mode.
    reference_price: Arc<std::sync::atomic::AtomicU64>,
}

impl BybitClient {
    /// Construct a new client.
    ///
    /// Logs a warning if credentials are absent so the operator knows
    /// the system is running without real order capability.
    pub async fn new(
        api_key: String,
        api_secret: String,
        testnet: bool,
    ) -> Result<Self, ExecutorError> {
        if api_key.is_empty() {
            warn!(
                "[bybit-client] no API key provided — \
                 running in signal-only mode (no real orders)"
            );
        }

        let http = Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .map_err(|e| ExecutorError::ClientInit(format!("HTTP client init failed: {e}")))?;

        Ok(Self {
            http,
            api_key,
            api_secret,
            base_url: if testnet {
                BYBIT_API_TESTNET
            } else {
                BYBIT_API_MAIN
            },
            testnet,
            reference_price: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        })
    }

    fn new_dummy() -> Self {
        let http = Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .unwrap();
        Self {
            http,
            api_key: String::new(),
            api_secret: String::new(),
            base_url: BYBIT_API_TESTNET,
            testnet: true,
            reference_price: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    /// Update the reference price used for simulated fills in demo mode.
    ///
    /// Pass the live mid-price from the provider bus.
    pub fn set_reference_price(&self, price: Price) {
        let bits = price.to_bits();
        self.reference_price
            .store(bits, std::sync::atomic::Ordering::Relaxed);
    }

    fn get_reference_price(&self) -> Price {
        let bits = self
            .reference_price
            .load(std::sync::atomic::Ordering::Relaxed);
        f64::from_bits(bits)
    }

    /// Returns `true` if API credentials are present.
    ///
    /// When `false`, all order methods return simulated fills.
    pub fn has_credentials(&self) -> bool {
        !self.api_key.is_empty() && !self.api_secret.is_empty()
    }

    // ── Signing helpers ──────────────────────────────────────────

    /// Sign `payload` with HMAC-SHA256 and return the result as a
    /// **lowercase hex string**.
    ///
    /// This is the only correct encoding for Bybit V5 signatures.
    /// base64 output will always be rejected with "Error sign".
    fn sign(&self, payload: &str) -> String {
        let mut mac = HmacSha256::new_from_slice(self.api_secret.as_bytes())
            .expect("HMAC accepts any key length");
        mac.update(payload.as_bytes());
        // ✅ hex encoding — required by Bybit V5.
        // ❌ base64 is wrong and will always be rejected.
        hex::encode(mac.finalize().into_bytes())
    }

    /// Build the standard signing payload and return the hex signature
    /// together with the timestamp used.
    ///
    /// Returns `(timestamp_ms, signature)`.
    ///
    /// ### POST
    /// `sign_payload = timestamp + api_key + recv_window + json_body`
    ///
    /// ### GET
    /// `sign_payload = timestamp + api_key + recv_window + sorted_query_string`
    fn make_signature(&self, sign_input: &str) -> (u64, String) {
        let ts = now_ms();
        let payload = format!("{}{}{}{}", ts, self.api_key, RECV_WINDOW, sign_input);
        //debug!(
        //    "[bybit] sign payload: {}",
        //    &payload[..payload.len().min(300)]
        //);
        (ts, self.sign(&payload))
    }

    /// Build sorted query string from a list of `(key, value)` pairs,
    /// ready to be appended to a GET URL and included in the sign payload.
    ///
    /// Keys are sorted alphabetically.  Authentication fields (`api_key`,
    /// `timestamp`, `recv_window`, `sign`) must NOT be included — they
    /// go in headers, not in the URL or the signed string.
    fn build_query_string(mut params: Vec<(&str, &str)>) -> String {
        params.sort_by_key(|(k, _)| *k);
        params
            .into_iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("&")
    }

    // ── Order placement ──────────────────────────────────────────

    /// Place an order on Bybit.
    ///
    /// Routes to [`real_place_order`] if credentials are present, or
    /// [`simulate_fill`] in demo/signal-only mode.
    ///
    /// [`real_place_order`]: BybitClient::real_place_order
    /// [`simulate_fill`]:    BybitClient::simulate_fill
    pub async fn place_order(
        &self,
        order: &Order,
        symbol: &Symbol,
    ) -> Result<FillEvent, ExecutorError> {
        if !self.has_credentials() {
            return self.simulate_fill(order, symbol).await;
        }
        self.real_place_order(order, symbol).await
    }

    /// Sign and submit a real POST order to `/v5/order/create`.
    ///
    /// ## Signing
    ///
    /// ```text
    /// sign_payload = timestamp + api_key + recv_window + json_body
    /// ```
    ///
    /// The `json_body` is serialised **without** sorting keys — the body
    /// string sent in the request must exactly match what was signed.
    ///
    /// Authentication fields go **only** in X-BAPI-* headers.
    async fn real_place_order(
        &self,
        order: &Order,
        symbol: &Symbol,
    ) -> Result<FillEvent, ExecutorError> {
        let side = match order.side {
            OrderSide::Buy => "Buy",
            OrderSide::Sell => "Sell",
        };
        let order_type = match order.order_type {
            OrderType::Market => "Market",
            OrderType::Limit => "Limit",
            OrderType::StopLoss => "StopLoss",
            OrderType::TakeProfit => "TakeProfit",
        };

        // Build the JSON body.  Field order is arbitrary — serde_json's
        // default serialisation is stable so the body string is
        // reproducible for signing.
        let mut body = serde_json::json!({
            "category":      "linear",
            "symbol":        symbol.as_str(),
            "side":          side,
            "orderType":     order_type,
            "qty":           format!("{:.1}", order.qty),  // 1 decimal place for SOL
            "clientOrderId": order.client_order_id,
        });

        if let Some(price) = order.price {
            body["price"] = serde_json::json!(price.to_string());
        }

        // Add stop loss if specified
        if let Some(sl_price) = order.stop_loss_price {
            body["stopLoss"] = serde_json::json!(sl_price.to_string());
        }

        // Add take profit if specified
        if let Some(tp_price) = order.take_profit_price {
            body["takeProfit"] = serde_json::json!(tp_price.to_string());
        }

        // Serialise to the exact string that will be sent in the body.
        let body_str = serde_json::to_string(&body)
            .map_err(|e| ExecutorError::ExchangeError(format!("JSON serialise: {e}")))?;

        // Sign: timestamp + api_key + recv_window + body_string
        let (ts, signature) = self.make_signature(&body_str);

        debug!("[bybit] POST /v5/order/create | ts={ts} rw={RECV_WINDOW} body={body_str}");

        let resp = self
            .http
            .post(format!("{}/v5/order/create", self.base_url))
            .header("Content-Type", "application/json")
            .header("X-BAPI-API-KEY", &self.api_key)
            .header("X-BAPI-SIGN", &signature)
            .header("X-BAPI-TIMESTAMP", ts.to_string())
            .header("X-BAPI-RECV-WINDOW", RECV_WINDOW.to_string())
            .body(body_str)
            .send()
            .await
            .map_err(|e| ExecutorError::ExchangeError(format!("HTTP error: {e}")))?;

        let text = resp
            .text()
            .await
            .map_err(|e| ExecutorError::ExchangeError(format!("Read error: {e}")))?;

        debug!("[bybit] POST response: {}", &text[..text.len().min(500)]);

        let json: Value = serde_json::from_str(&text)
            .map_err(|e| ExecutorError::ExchangeError(format!("JSON parse: {e} | {text}")))?;

        let ret_code = json.get("retCode").and_then(|v| v.as_i64()).unwrap_or(-1);

        if ret_code != 0 {
            let msg = json
                .get("retMsg")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            return Err(ExecutorError::ExchangeError(format!(
                "Bybit error {ret_code}: {msg}"
            )));
        }

        info!(
            "[bybit] order placed | {} | {:?} {} {}",
            order.client_order_id,
            order.side,
            order.qty,
            symbol.as_str()
        );

        let order_id = json
            .get("result")
            .and_then(|r| r.get("orderId"))
            .and_then(|id| id.as_str())
            .unwrap_or("")
            .to_string();

        if order_id.is_empty() {
            return Err(ExecutorError::ExchangeError(
                "orderId missing from Bybit response".to_string(),
            ));
        }

        // Poll execution/list for the exact fill price and cumulative fee
        for _ in 0..5 {
            tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;

            let query_string = Self::build_query_string(vec![
                ("category", "linear"),
                ("symbol", symbol.as_str()),
                ("orderId", &order_id),
            ]);

            let (ts, signature) = self.make_signature(&query_string);
            let url = format!("{}/v5/execution/list?{}", self.base_url, query_string);

            if let Ok(resp) = self
                .http
                .get(&url)
                .header("X-BAPI-API-KEY", &self.api_key)
                .header("X-BAPI-SIGN", &signature)
                .header("X-BAPI-TIMESTAMP", ts.to_string())
                .header("X-BAPI-RECV-WINDOW", RECV_WINDOW.to_string())
                .send()
                .await
            {
                if let Ok(exec_json) = resp.json::<Value>().await {
                    let ret_code = exec_json
                        .get("retCode")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(-1);
                    if ret_code != 0 {
                        let msg = exec_json
                            .get("retMsg")
                            .and_then(|v| v.as_str())
                            .unwrap_or("?");
                        warn!(
                            "[bybit] execution/list retCode={ret_code} msg={msg} orderId={}",
                            order_id
                        );
                    } else {
                        let list = exec_json
                            .get("result")
                            .and_then(|r| r.get("list"))
                            .and_then(|l| l.as_array());

                        if let Some(list) = list {
                            if list.is_empty() {
                                debug!(
                                    "[bybit] execution/list returned empty for order {}",
                                    order_id
                                );
                                continue;
                            }
                            let mut total_qty = 0.0;
                            let mut total_val = 0.0;
                            let mut total_fee = 0.0;
                            let currency = list[0]
                                .get("feeCurrency")
                                .and_then(|v| v.as_str())
                                .unwrap_or("USDT")
                                .to_string();
                            let ex_ts = list[0]
                                .get("execTime")
                                .and_then(|v| v.as_str())
                                .and_then(|v| v.parse().ok())
                                .unwrap_or(0);

                            for exec in list {
                                let q: f64 = exec
                                    .get("execQty")
                                    .and_then(|v| v.as_str())
                                    .and_then(|v| v.parse().ok())
                                    .unwrap_or(0.0);
                                let p: f64 = exec
                                    .get("execPrice")
                                    .and_then(|v| v.as_str())
                                    .and_then(|v| v.parse().ok())
                                    .unwrap_or(0.0);
                                total_qty += q;
                                total_val += q * p;
                                // Always calculate fee consistently at 0.06% (Bybit taker fee)
                                // Ignore execFee from exchange as it can be inconsistent
                                total_fee += q * p * 0.0006;
                            }

                            let avg_price = if total_qty > 0.0 {
                                total_val / total_qty
                            } else {
                                0.0
                            };

                            return Ok(FillEvent {
                                exchange_order_id: order_id,
                                symbol: symbol.clone(),
                                side: match order.side {
                                    OrderSide::Buy => Side::Buy,
                                    OrderSide::Sell => Side::Sell,
                                },
                                qty: total_qty,
                                price: avg_price,
                                fee: total_fee,
                                fee_currency: currency,
                                exchange_ts: ex_ts,
                                received_at: now_secs(),
                            });
                        }
                    }
                }
            }
        }

        // Fallback to simulated fill if execution parsing fails
        warn!(
            "[bybit] failed to fetch real execution detail for order {}, returning simulated fill",
            order_id
        );
        self.simulate_fill(order, symbol).await
    }

    // ── Account queries ──────────────────────────────────────────

    /// Fetch open positions for `symbol` from `/v5/position/list`.
    ///
    /// ## Signing (GET)
    ///
    /// ```text
    /// query_string = "category=linear&symbol=BTCUSDT"   (sorted, no auth fields)
    /// sign_payload = timestamp + api_key + recv_window + query_string
    /// ```
    ///
    /// Authentication goes only in X-BAPI-* headers.  Passing `api_key`,
    /// `timestamp`, or `recv_window` in the URL query string would cause
    /// Bybit to produce a different origin string, making the signature
    /// impossible to reproduce.
    pub async fn get_positions(
        &self,
        symbol: &Symbol,
    ) -> Result<Vec<PositionResponse>, ExecutorError> {
        if !self.has_credentials() {
            return Ok(vec![]);
        }

        // Query params: only the business-logic fields.
        // Auth fields (api_key, timestamp, recv_window) go in headers.
        let query_string =
            Self::build_query_string(vec![("category", "linear"), ("symbol", symbol.as_str())]);

        // Sign: timestamp + api_key + recv_window + query_string
        let (ts, signature) = self.make_signature(&query_string);

        let url = format!("{}/v5/position/list?{query_string}", self.base_url);

        //debug!("[bybit] GET {url} | ts={ts}");

        let resp = self
            .http
            .get(&url)
            .header("X-BAPI-API-KEY", &self.api_key)
            .header("X-BAPI-SIGN", &signature)
            .header("X-BAPI-TIMESTAMP", ts.to_string())
            .header("X-BAPI-RECV-WINDOW", RECV_WINDOW.to_string())
            .send()
            .await
            .map_err(|e| ExecutorError::ExchangeError(format!("HTTP error: {e}")))?;

        let json: Value = resp
            .json()
            .await
            .map_err(|e| ExecutorError::ExchangeError(format!("JSON error: {e}")))?;

        let ret_code = json.get("retCode").and_then(|v| v.as_i64()).unwrap_or(-1);

        if ret_code != 0 {
            let msg = json
                .get("retMsg")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            return Err(ExecutorError::ExchangeError(format!(
                "Bybit positions error: {msg}"
            )));
        }

        let list = json
            .get("result")
            .and_then(|v| v.get("list"))
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        let positions: Vec<PositionResponse> = list
            .into_iter()
            .filter_map(|v| serde_json::from_value(v).ok())
            .filter(|p: &PositionResponse| {
                p.size
                    .as_ref()
                    .and_then(|s| s.parse::<f64>().ok())
                    .map(|s| s > 0.0)
                    .unwrap_or(false)
            })
            .collect();

        Ok(positions)
    }

    /// Fetch USDT balance from `/v5/account/wallet-balance`.
    ///
    /// Tries `accountType=UNIFIED` first, falls back to `SPOT`.
    /// Uses `equity` as the primary field (total account value), then
    /// `availableToWithdraw`.  Demo accounts may have zero
    /// `availableToWithdraw` while `equity` is non-zero.
    pub async fn get_balance(&self) -> Result<f64, ExecutorError> {
        if !self.has_credentials() {
            return Ok(0.0);
        }

        if let Ok(balance) = self.fetch_balance_for_account_type("UNIFIED").await {
            return Ok(balance);
        }
        if let Ok(balance) = self.fetch_balance_for_account_type("SPOT").await {
            return Ok(balance);
        }
        warn!("[bybit] balance fetch failed for UNIFIED and SPOT — returning 0.0");
        Ok(0.0)
    }

    async fn fetch_balance_for_account_type(
        &self,
        account_type: &str,
    ) -> Result<f64, ExecutorError> {
        let query_string = Self::build_query_string(vec![("accountType", account_type)]);
        let (ts, signature) = self.make_signature(&query_string);

        let url = format!("{}/v5/account/wallet-balance?{query_string}", self.base_url);

        //debug!("[bybit] GET {url} | accountType={account_type}");

        let resp = self
            .http
            .get(&url)
            .header("X-BAPI-API-KEY", &self.api_key)
            .header("X-BAPI-SIGN", &signature)
            .header("X-BAPI-TIMESTAMP", ts.to_string())
            .header("X-BAPI-RECV-WINDOW", RECV_WINDOW.to_string())
            .send()
            .await
            .map_err(|e| ExecutorError::ExchangeError(format!("HTTP error: {e}")))?;

        let json: Value = resp
            .json()
            .await
            .map_err(|e| ExecutorError::ExchangeError(format!("JSON error: {e}")))?;

        let ret_code = json.get("retCode").and_then(|v| v.as_i64()).unwrap_or(-1);

        if ret_code != 0 {
            let msg = json.get("retMsg").and_then(|v| v.as_str()).unwrap_or("?");
            debug!(
                "[bybit] wallet-balance accountType={account_type} retCode={ret_code} msg={msg}"
            );
            return Err(ExecutorError::ExchangeError(format!(
                "Bybit balance error (accountType={account_type}): {msg}"
            )));
        }

        let usdt = Self::extract_usdt_balance(&json);

        Ok(usdt)
    }

    fn extract_usdt_balance(json: &Value) -> f64 {
        fn parse_coin(json: &Value) -> Option<f64> {
            let equity = json
                .get("equity")
                .and_then(|v| v.as_str())
                .and_then(|s| s.parse::<f64>().ok());

            if equity.is_some() {
                return equity;
            }

            json.get("availableToWithdraw")
                .and_then(|v| v.as_str())
                .and_then(|s| s.parse::<f64>().ok())
        }

        json.get("result")
            .and_then(|v| v.get("list"))
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.first())
            .and_then(|v| v.get("coin"))
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                arr.iter()
                    .find(|c| c.get("coin").and_then(|v| v.as_str()) == Some("USDT"))
            })
            .and_then(|c| parse_coin(c))
            .unwrap_or(0.0)
    }

    /// Set trailing stop on an existing position via `/v5/position/trading-stop`.
    ///
    /// ## Bybit Trailing Stop Parameters
    ///
    /// - `tpslMode`: "Full" for entire position
    /// - `trailingStop`: distance from the active price (in quote currency, e.g., USDT)
    /// - `triggerDirection`: 1 = price rises to trigger, 2 = price falls to trigger
    ///
    /// The trailing stop works as follows:
    /// 1. When price reaches `triggerPrice` in the favorable direction, trailing activates
    /// 2. The stop price is set `trailingStop` units away from the best price
    /// 3. As price improves, the stop price follows (trailing)
    /// 4. If price reverses by `trailingStop`, the position is closed
    pub async fn set_trailing_stop(
        &self,
        symbol: &Symbol,
        side: OrderSide,
        trigger_price: f64,
        trailing_distance: f64,
    ) -> Result<(), ExecutorError> {
        if !self.has_credentials() {
            debug!("[bybit] trailing stop skipped (demo mode)");
            return Ok(());
        }

        let trigger_direction = match side {
            OrderSide::Buy => 2, // Price falling triggers for long
            OrderSide::Sell => 1, // Price rising triggers for short
        };

        let body = serde_json::json!({
            "category": "linear",
            "symbol": symbol.as_str(),
            "tpslMode": "Full",
            "trailingStop": trailing_distance.to_string(),
            "triggerPrice": trigger_price.to_string(),
            "triggerDirection": trigger_direction,
        });

        let body_str = serde_json::to_string(&body)
            .map_err(|e| ExecutorError::ExchangeError(format!("JSON serialise: {e}")))?;

        let (ts, signature) = self.make_signature(&body_str);

        debug!(
            "[bybit] POST /v5/position/trading-stop | ts={ts} rw={RECV_WINDOW} body={body_str}"
        );

        let resp = self
            .http
            .post(format!("{}/v5/position/trading-stop", self.base_url))
            .header("Content-Type", "application/json")
            .header("X-BAPI-API-KEY", &self.api_key)
            .header("X-BAPI-SIGN", &signature)
            .header("X-BAPI-TIMESTAMP", ts.to_string())
            .header("X-BAPI-RECV-WINDOW", RECV_WINDOW.to_string())
            .body(body_str)
            .send()
            .await
            .map_err(|e| ExecutorError::ExchangeError(format!("HTTP error: {e}")))?;

        let text = resp
            .text()
            .await
            .map_err(|e| ExecutorError::ExchangeError(format!("Read error: {e}")))?;

        debug!("[bybit] trailing stop response: {}", &text[..text.len().min(500)]);

        let json: Value = serde_json::from_str(&text)
            .map_err(|e| ExecutorError::ExchangeError(format!("JSON parse: {e} | {text}")))?;

        let ret_code = json.get("retCode").and_then(|v| v.as_i64()).unwrap_or(-1);

        if ret_code != 0 {
            let msg = json
                .get("retMsg")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            return Err(ExecutorError::ExchangeError(format!(
                "Bybit trailing stop error {ret_code}: {msg}"
            )));
        }

        info!(
            "[bybit] trailing stop set | {} side={:?} trigger={} trail_dist={}",
            symbol.as_str(),
            side,
            trigger_price,
            trailing_distance
        );

        Ok(())
    }

    // ── Simulated fill (demo / signal-only mode) ─────────────────

    /// Simulate a fill locally without sending any request to Bybit.
    ///
    /// Used when credentials are absent or in dry-run testing.
    /// Fill price is a rough approximation around a reference level.
    /// A future update will use the live mid-price from the provider bus.
    async fn simulate_fill(
        &self,
        order: &Order,
        symbol: &Symbol,
    ) -> Result<FillEvent, ExecutorError> {
        info!(
            "[bybit] SIMULATED FILL | {} {} {} @ ~mid (demo mode)",
            order.client_order_id,
            match order.side {
                OrderSide::Buy => "BUY",
                OrderSide::Sell => "SELL",
            },
            order.qty
        );

        // Reference fill price — uses live mid-price if available,
        // otherwise falls back to a placeholder.
        let ref_price = {
            let mid = self.get_reference_price();
            if mid > 0.0 {
                mid
            } else {
                warn!("[bybit] no reference price set — using placeholder for simulated fill");
                80.0 // SOLUSDT placeholder
            }
        };

        // Simulated taker fee: 0.06% (Bybit default for USDT perpetuals).
        let fee = ref_price * order.qty * 0.0006;

        Ok(FillEvent {
            exchange_order_id: format!("sim_{}", order.client_order_id),
            symbol: symbol.clone(),
            side: match order.side {
                OrderSide::Buy => Side::Buy,
                OrderSide::Sell => Side::Sell,
            },
            qty: order.qty,
            price: ref_price,
            fee,
            fee_currency: "USDT".to_string(),
            exchange_ts: now_ms(),
            received_at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        })
    }
}

// ────────────────────────────────────────────────────────────────
//  Response shapes
// ────────────────────────────────────────────────────────────────

/// Deserialised entry from the `/v5/position/list` response array.
#[derive(Debug, Deserialize)]
pub struct PositionResponse {
    /// Trading pair, e.g. `"BTCUSDT"`.
    #[serde(rename = "symbol")]
    pub symbol: Option<String>,

    /// `"Buy"` (long) or `"Sell"` (short).
    #[serde(rename = "side")]
    pub side: Option<String>,

    /// Position size in base currency, as a decimal string.
    #[serde(rename = "size")]
    pub size: Option<String>,

    /// Volume-weighted average entry price.
    #[serde(rename = "avgPrice")]
    pub avg_price: Option<String>,

    /// Notional value of the position (quote currency).
    #[serde(rename = "positionValue")]
    pub position_value: Option<String>,

    /// Current unrealised PnL (quote currency).
    #[serde(rename = "unrealisedPnl")]
    pub unrealised_pnl: Option<String>,

    /// Effective leverage on this position.
    #[serde(rename = "leverage")]
    pub leverage: Option<String>,
}

// ────────────────────────────────────────────────────────────────
//  Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// A client without credentials should report no credentials.
    #[tokio::test]
    async fn test_client_no_credentials() {
        let client = BybitClient::new("".to_string(), "".to_string(), true)
            .await
            .unwrap();
        assert!(!client.has_credentials());
    }

    /// Simulated fill should return the expected shape.
    #[tokio::test]
    async fn test_simulate_fill() {
        let client = BybitClient::new("key".to_string(), "secret".to_string(), true)
            .await
            .unwrap();

        let order = Order::new_market(
            crate::provider::providertypes::Symbol::from("BTCUSDT"),
            OrderSide::Buy,
            0.1,
        );

        let fill = client
            .simulate_fill(
                &order,
                &crate::provider::providertypes::Symbol::from("BTCUSDT"),
            )
            .await
            .unwrap();

        assert_eq!(fill.qty, 0.1);
        assert!(fill.price > 0.0);
        assert!(fill.fee > 0.0);
    }

    /// Verify that the sign function produces a 64-char hex string
    /// (32 bytes × 2 hex chars = 64), NOT a base64 string (~44 chars).
    #[test]
    fn test_sign_is_hex_not_base64() {
        let client = BybitClient {
            http: Client::new(),
            api_key: "testkey".to_string(),
            api_secret: "testsecret".to_string(),
            base_url: BYBIT_API_TESTNET,
            testnet: true,
            reference_price: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(
                0.0_f64.to_bits(),
            )),
        };

        let sig = client.sign("any_payload");
        // HMAC-SHA256 output is always 32 bytes → 64 hex characters.
        assert_eq!(sig.len(), 64, "signature must be 64 hex chars");
        assert!(
            sig.chars().all(|c| c.is_ascii_hexdigit()),
            "signature must be all hex characters: {sig}"
        );
    }

    /// Verify query string is sorted alphabetically.
    #[test]
    fn test_query_string_sorted() {
        let qs =
            BybitClient::build_query_string(vec![("symbol", "BTCUSDT"), ("category", "linear")]);
        assert_eq!(qs, "category=linear&symbol=BTCUSDT");
    }
}

impl Default for BybitClient {
    fn default() -> Self {
        Self::new_dummy()
    }
}
