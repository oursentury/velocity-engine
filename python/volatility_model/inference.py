"""
Volatility Observer Model Inference
Predicts volatility confidence for upcoming hours.
Uses Logistic Regression model for better confidence/sample tradeoffs.
"""

import pickle
import sys
import time
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

# Paths (same directory as this script)
# Override with environment variable: export SYMBOL=FARTCOINUSDT
import os

SYMBOL = os.environ.get("SYMBOL", "SOLUSDT")


def get_model_paths():
    symbol_lower = SYMBOL.lower().replace("usdt", "")
    return (
        f"{symbol_lower}_model_weights_v2_rf.pkl",
        f"{symbol_lower}_scaler_v2.pkl",
        f"{symbol_lower}_feature_config_v2.pkl",
    )


MODEL_PATH, SCALER_PATH, FEATURE_CONFIG_PATH = get_model_paths()

# API
BYBIT_API_URL = "https://api.bybit.com"
INTERVAL = "15"

# Simple cache for predictions (5 min TTL)
_prediction_cache = {"result": None, "time": 0}
CACHE_TTL_SECONDS = 300


# Feature calculation (must match training)
def calculate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate features for prediction."""
    df = df.copy()

    # Time features (cyclical)
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["day_of_month"] = df["timestamp"].dt.day
    df["week_of_year"] = df["timestamp"].dt.isocalendar().week
    df["month"] = df["timestamp"].dt.month

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["dom_sin"] = np.sin(2 * np.pi * df["day_of_month"] / 31)
    df["dom_cos"] = np.cos(2 * np.pi * df["day_of_month"] / 31)
    df["woy_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["woy_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Time flags
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_month_start"] = (df["day_of_month"] <= 5).astype(int)
    df["is_month_end"] = (df["day_of_month"] >= 25).astype(int)
    df["is_friday"] = (df["day_of_week"] == 4).astype(int)
    df["is_monday"] = (df["day_of_week"] == 0).astype(int)

    # Returns
    df["returns"] = df["close"].pct_change()

    # Volatility
    for window in [4, 8]:
        df[f"volatility_{window}"] = df["returns"].rolling(window).std()

    # Range
    df["range"] = (df["high"] - df["low"]) / df["close"] * 100
    for window in [4, 8]:
        df[f"range_{window}"] = df["range"].rolling(window).mean()

    # SMAs
    df["sma_8"] = df["close"].rolling(8).mean()
    df["close_to_sma_8"] = (df["close"] - df["sma_8"]) / df["sma_8"] * 100

    # Momentum
    for window in [4, 8]:
        df[f"momentum_{window}"] = df["close"] / df["close"].shift(window) - 1

    # Volume
    df["volume_ma_8"] = df["volume"].rolling(8).mean()
    df["volume_ratio"] = df["volume"] / df["volume_ma_8"]

    # Gap and candles
    df["gap"] = (df["open"] - df["close"].shift(1)) / df["close"].shift(1) * 100
    df["body"] = abs(df["close"] - df["open"]) / df["close"] * 100
    df["upper_wick"] = (
        (df["high"] - df[["open", "close"]].max(axis=1)) / df["close"] * 100
    )
    df["lower_wick"] = (
        (df[["open", "close"]].min(axis=1) - df["low"]) / df["close"] * 100
    )

    # Additional features
    df["returns_8"] = df["close"].pct_change(8)
    df["returns_std"] = df["returns"].rolling(8).std()

    # ATR
    tr1 = df["high"] - df["low"]
    tr2 = abs(df["high"] - df["close"].shift(1))
    tr3 = abs(df["low"] - df["close"].shift(1))
    df["tr"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["atr"] = df["tr"].rolling(8).mean()
    df["atr_pct"] = df["atr"] / df["close"] * 100

    # Volume volatility
    df["volume_std"] = df["volume"].rolling(8).std()

    # Price position
    df["high_low_ratio"] = df["high"] / df["low"]
    df["close_position"] = (df["close"] - df["low"]) / (df["high"] - df["low"] + 1e-10)

    # New features for big moves (added in training)
    df["volume_std_16"] = df["volume"].rolling(16).std()
    df["volume_zscore"] = (df["volume"] - df["volume_ma_8"]) / (
        df["volume_std_16"] + 1e-10
    )
    df["volume_spike"] = (df["volume_ratio"] > 2.0).astype(int)

    # Consecutive direction
    df["up_candle"] = (df["close"] > df["open"]).astype(int)
    df["down_candle"] = (df["close"] < df["open"]).astype(int)
    df["consecutive_up"] = df["up_candle"].rolling(4).sum()
    df["consecutive_down"] = df["down_candle"].rolling(4).sum()

    # Range expansion
    df["range_4_ma"] = df["range"].rolling(4).mean()
    df["range_16_ma"] = df["range"].rolling(16).mean()
    df["range_expansion"] = df["range_4_ma"] / (df["range_16_ma"] + 1e-10)

    # RSI-like momentum
    df["gain"] = df["close"].diff().clip(lower=0)
    df["loss"] = (-df["close"].diff()).clip(lower=0)
    df["avg_gain"] = df["gain"].rolling(8).mean()
    df["avg_loss"] = df["loss"].rolling(8).mean()
    df["rs"] = df["avg_gain"] / (df["avg_loss"] + 1e-10)
    df["rsi"] = 100 - (100 / (1 + df["rs"]))

    # Bollinger position
    df["sma_16"] = df["close"].rolling(16).mean()
    df["std_16"] = df["close"].rolling(16).std()
    df["upper_band"] = df["sma_16"] + 2 * df["std_16"]
    df["lower_band"] = df["sma_16"] - 2 * df["std_16"]
    df["bollinger_position"] = (df["close"] - df["lower_band"]) / (
        df["upper_band"] - df["lower_band"] + 1e-10
    )

    # ATR ratio
    df["atr_16"] = df["atr"].rolling(16).mean()
    df["atr_ratio"] = df["atr"] / (df["atr_16"] + 1e-10)

    # High-low spread
    df["hl_spread"] = (df["high"] - df["low"]) / df["close"] * 100

    # Returns acceleration
    df["returns_4"] = df["close"].pct_change(4)
    df["returns_accel"] = df["returns_4"] - df["returns"].rolling(4).mean()

    # VWAP
    df["vwap_approx"] = (df["close"] * df["volume"]).rolling(8).sum() / (
        df["volume"].rolling(8).sum() + 1e-10
    )
    df["price_vs_vwap"] = (df["close"] - df["vwap_approx"]) / df["vwap_approx"] * 100

    # Clean up
    drop_cols = [
        "gain",
        "loss",
        "avg_gain",
        "avg_loss",
        "rs",
        "tr",
        "up_candle",
        "down_candle",
        "range_4_ma",
        "range_16_ma",
        "sma_16",
        "std_16",
        "upper_band",
        "lower_band",
        "atr_16",
        "vwap_approx",
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    return df


def fetch_latest_candles(hours_back: int = 2) -> pd.DataFrame:
    """Fetch latest candles from Bybit."""
    url = f"{BYBIT_API_URL}/v5/market/kline"
    start_time = int((datetime.now() - timedelta(hours=hours_back)).timestamp() * 1000)

    session = requests.Session()
    all_candles = []
    while start_time < int(datetime.now().timestamp() * 1000):
        params = {
            "category": "linear",
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "startTime": start_time,
            "limit": 200,
        }

        try:
            response = session.get(url, params=params, timeout=10)
            data = response.json()
        except Exception as e:
            print(f"fetch error: {e}", file=sys.stderr)
            break

        if data.get("retCode") != 0:
            print(f"API error: {data.get('retMsg')}", file=sys.stderr)
            break

        candles = data["result"]["list"]
        if not candles:
            break

        all_candles.extend(candles)
        start_time = int(candles[-1][0]) + 15000

    print(f"fetched {len(all_candles)} candles", file=sys.stderr)

    # Convert to DataFrame (pandas infers columns from data structure)
    df = pd.DataFrame(all_candles)
    df.columns = ["timestamp", "open", "high", "low", "close", "volume", "turnover"]

    for col in ["open", "high", "low", "close", "volume", "turnover"]:
        df[col] = df[col].astype(float)

    # Safe timestamp conversion - use pd.to_numeric first to avoid overflow
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce")
    df = (
        df.drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    return df


class VolatilityPredictor(nn.Module):
    """Neural network model."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.BatchNorm1d(hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout // 2),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(self, x):
        return self.network(x)


class VolatilityObserver:
    """Observer that predicts volatility confidence using LR model."""

    def __init__(self, model_dir: str = "."):
        self.model_dir = model_dir
        self.lr_model = None  # Logistic Regression
        self.scaler = None
        self.feature_columns = None
        self.df = None  # Local candle DataFrame
        self.last_prediction = (0.5, 0.0)  # Cache last prediction

    def load(self) -> bool:
        """Load Random Forest v2 model and scaler."""
        import os
        from sklearn.ensemble import RandomForestClassifier

        # Use symbol-specific model paths
        symbol_lower = SYMBOL.lower().replace("usdt", "")
        model_path = os.path.join(
            self.model_dir, f"{symbol_lower}_model_weights_v2_rf.pkl"
        )
        scaler_path = os.path.join(self.model_dir, f"{symbol_lower}_scaler_v2.pkl")
        config_path = os.path.join(
            self.model_dir, f"{symbol_lower}_feature_config_v2.pkl"
        )

        if not all(os.path.exists(p) for p in [model_path, scaler_path, config_path]):
            print(
                f"Model files not found for {SYMBOL}. Run train.py with SYMBOL={SYMBOL}",
                file=sys.stderr,
            )
            return False

        # Load config
        with open(config_path, "rb") as f:
            config = pickle.load(f)
            self.feature_columns = config["feature_columns"]

        # Load scaler
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        # Load Random Forest model
        try:
            with open(model_path, "rb") as f:
                self.lr_model = pickle.load(f)
            print(
                f"VolatilityObserver (Random Forest v2 for {SYMBOL}) loaded successfully"
            )
        except Exception as e:
            print(f"Failed to load model: {e}", file=sys.stderr)
            self.lr_model = None
            return False

        return True

    def init_with_candles(self, df: pd.DataFrame):
        """Initialize with candles fetched from API."""
        self.df = df.copy()
        self.predict_local()  # Initial prediction

    def update_candle(
        self,
        timestamp: int,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ):
        """Update local DataFrame with new candle from WebSocket."""
        if self.df is None:
            return

        # timestamp is ms
        ts = pd.to_datetime(timestamp, unit="ms")

        # Check if we need to append or update
        if len(self.df) > 0 and self.df["timestamp"].iloc[-1] >= ts:
            # Update existing candle
            self.df.iloc[-1] = [ts, open, high, low, close, volume, 0]
        else:
            # Append new candle
            new_row = pd.DataFrame(
                [[ts, open, high, low, close, volume, 0]], columns=self.df.columns
            )
            self.df = pd.concat([self.df, new_row], ignore_index=True)

        # Keep last 200 candles
        if len(self.df) > 200:
            self.df = self.df.tail(200).reset_index(drop=True)

        # Predict after update
        self.predict_local()

    def predict_local(self):
        """Predict on local data without API call."""
        if self.lr_model is None or self.scaler is None or self.df is None:
            self.last_prediction = (0.5, 0.0)
            return

        # Need at least 20 candles for features with window 16
        if len(self.df) < 20:
            print(
                f"predict_local: only {len(self.df)} candles, need 20+", file=sys.stderr
            )
            self.last_prediction = (0.5, 0.0)
            return

        try:
            df = calculate_features(self.df)
            # Drop rows with NaN in features (from rolling window)
            df = df.dropna(subset=self.feature_columns)
            if len(df) == 0:
                print("predict_local: no valid feature rows", file=sys.stderr)
                self.last_prediction = (0.5, 0.0)
                return

            features = df[self.feature_columns].iloc[-1:].values
            features = np.array(features, dtype=np.float64)
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            features_scaled = self.scaler.transform(features)
            prob = self.lr_model.predict_proba(features_scaled)[0][1]
            confidence = abs(prob - 0.5) * 2
            self.last_prediction = (float(prob), float(confidence))
            print(
                f"predict_local: prob={prob:.3f} conf={confidence:.3f}", file=sys.stderr
            )
        except Exception as e:
            print(f"predict_local error: {e}", file=sys.stderr)
            self.last_prediction = (0.5, 0.0)
            return

        try:
            df = calculate_features(self.df)
            features = df[self.feature_columns].iloc[-1:].values
            features = np.array(features, dtype=np.float64)
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            features_scaled = self.scaler.transform(features)
            prob = self.lr_model.predict_proba(features_scaled)[0][1]
            confidence = abs(prob - 0.5) * 2
            self.last_prediction = (float(prob), float(confidence))
        except Exception as e:
            print(f"predict_local error: {e}", file=sys.stderr)
            self.last_prediction = (0.5, 0.0)

    def predict(self, cached_df: Optional[pd.DataFrame] = None) -> Tuple[float, float]:
        """Get volatility prediction for next 1 hour.

        Args:
            cached_df: Optional pre-fetched DataFrame to avoid API call

        Returns:
            Tuple of (probability_high_volatility, confidence)
            - probability: 0-1, chance of high volatility
            - confidence: 0-1, how sure the model is
        """
        global _prediction_cache

        if self.lr_model is None or self.scaler is None:
            return 0.5, 0.0

        # Check cache
        now = time.time()
        if (
            _prediction_cache["result"] is not None
            and (now - _prediction_cache["time"]) < CACHE_TTL_SECONDS
        ):
            return _prediction_cache["result"]

        try:
            # Use cached data if provided, otherwise try to fetch
            if cached_df is None:
                df = fetch_latest_candles(hours_back=2)
            else:
                df = cached_df
        except Exception as e:
            print(f"Failed to fetch data: {e}", file=sys.stderr)
            # Return uncertain prediction if we can't get data
            return 0.5, 0.0

        # Calculate features
        df = calculate_features(df)

        # Get last row features
        features = df[self.feature_columns].iloc[-1:].values

        # Handle NaN and inf (use 0)
        features = np.array(features, dtype=np.float64)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        # Scale
        features_scaled = self.scaler.transform(features)

        # Predict probability
        prob = self.lr_model.predict_proba(features_scaled)[0][1]

        # Confidence: how far from uncertain center (0.5)
        confidence = abs(prob - 0.5) * 2

        result = (float(prob), float(confidence))
        _prediction_cache = {"result": result, "time": now}

        return result

    def should_trade(self, min_confidence: float = 0.5, min_prob: float = 0.5) -> bool:
        """Should we trade based on volatility prediction?

        Returns True if model predicts HIGH volatility with enough confidence.
        This INVERTS the emitter - we only trade when high vol is predicted.

        Args:
            min_confidence: Minimum model confidence required (0.5 = 50% away from 0.5)
            min_prob: Minimum probability of high volatility

        Returns:
            True if conditions are met (model predicts high vol, confident)
        """
        prob, confidence = self.predict()

        # Trade when: high volatility predicted AND confident
        return prob >= min_prob and confidence >= min_confidence

    def should_block(self, block_confidence: float = 0.7) -> bool:
        """Should we BLOCK trades based on low volatility prediction?

        Returns True if model is CONFIDENT that low volatility will occur.
        This is the INVERTED logic - block when model predicts low vol.

        Args:
            block_confidence: Minimum confidence to block (0.7 = 70% confident)

        Returns:
            True if model is confident about LOW volatility
        """
        prob, confidence = self.predict()

        # Block when: low volatility predicted AND very confident
        return prob < 0.5 and confidence >= block_confidence

    def get_prediction(self) -> Tuple[float, float]:
        """Get prediction from local data (no API call)."""
        return self.last_prediction


def main():
    """CLI for inference."""
    import time

    if len(sys.argv) > 1 and sys.argv[1] == "--predict":
        # Just predict and print
        observer = VolatilityObserver(".")
        if observer.load():
            print("Fetching data and predicting...", file=sys.stderr)
            prob, conf = observer.predict()
            print(f"{prob:.3f},{conf:.3f}")
        else:
            print("0.500,0.000")
    elif len(sys.argv) > 1 and sys.argv[1] == "--should-trade":
        # Should trade decision (trade when HIGH vol predicted)
        observer = VolatilityObserver(".")
        if observer.load():
            print("Checking if should trade...", file=sys.stderr)
            result = observer.should_trade()
            print("true" if result else "false")
        else:
            print("false")
    elif len(sys.argv) > 1 and sys.argv[1] == "--should-block":
        # Should block decision (block when LOW vol predicted with confidence)
        observer = VolatilityObserver(".")
        if observer.load():
            print("Checking if should block...", file=sys.stderr)
            result = observer.should_block()
            print("true" if result else "false")
        else:
            print("false")
    elif len(sys.argv) > 1 and sys.argv[1] == "--init":
        # Initialize with candles, run in local mode
        observer = VolatilityObserver(".")
        if observer.load():
            print("Fetching initial candles...", file=sys.stderr)
            df = fetch_latest_candles(10)  # Fetch 10 hours to get ~40 candles
            observer.init_with_candles(df)
            prob, conf = observer.get_prediction()
            print(f"{prob:.3f},{conf:.3f}")
        else:
            print("0.500,0.000")
    elif len(sys.argv) > 1 and sys.argv[1] == "--update":
        # Update with new candle, get prediction
        # Args: timestamp open high low close volume
        observer = VolatilityObserver(".")
        if observer.load():
            if len(sys.argv) >= 8:
                ts = int(sys.argv[2])
                o = float(sys.argv[3])
                h = float(sys.argv[4])
                l = float(sys.argv[5])
                c = float(sys.argv[6])
                v = float(sys.argv[7])
                observer.update_candle(ts, o, h, l, c, v)
            prob, conf = observer.get_prediction()
            print(f"{prob:.3f},{conf:.3f}")
        else:
            print("0.500,0.000")
        print(
            "  python inference.py --init            # Initialize with candles, run local"
        )
        print("  python inference.py --update TS O H L C V  # Update with new candle")


if __name__ == "__main__":
    main()
