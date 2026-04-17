"""
Volatility Observer Model Training
Predicts if next 1-2 hours will have high volatility/range.
Uses PyTorch for deep learning.
"""

import os
import pickle
import warnings
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_predict
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")


# ============================================================
# ACCURACY TRACKING
# ============================================================
class PredictionAccuracyTracker:
    """Tracks prediction accuracy by confidence level and prediction type."""

    def __init__(self):
        # Categories: (confidence_level, predicted_high_vol)
        # confidence_level: 'low' (<0.5), 'med' (0.5-0.7), 'high' (>=0.7)
        # predicted_high_vol: True/False
        self.categories = {
            ("low", True): {"total": 0, "correct": 0, "actual_high_vol": 0},
            ("low", False): {"total": 0, "correct": 0, "actual_high_vol": 0},
            ("med", True): {"total": 0, "correct": 0, "actual_high_vol": 0},
            ("med", False): {"total": 0, "correct": 0, "actual_high_vol": 0},
            ("high", True): {"total": 0, "correct": 0, "actual_high_vol": 0},
            ("high", False): {"total": 0, "correct": 0, "actual_high_vol": 0},
        }

    def classify_confidence(self, conf: float) -> str:
        if conf < 0.5:
            return "low"
        elif conf < 0.7:
            return "med"
        else:
            return "high"

    def record(self, prob: float, conf: float, actual_high_vol: bool):
        """Record a prediction and its outcome."""
        predicted_high_vol = prob >= 0.5
        conf_level = self.classify_confidence(conf)
        key = (conf_level, predicted_high_vol)

        self.categories[key]["total"] += 1
        if actual_high_vol:
            self.categories[key]["actual_high_vol"] += 1
        if predicted_high_vol == actual_high_vol:
            self.categories[key]["correct"] += 1

    def accuracy(self, key: Tuple[str, bool]) -> float:
        data = self.categories[key]
        if data["total"] == 0:
            return 0.0
        return data["correct"] / data["total"] * 100

    def print_report(self, model_name: str = ""):
        """Print detailed accuracy report."""
        if model_name:
            print(f"\n{'=' * 60}")
            print(f"  {model_name} - PREDICTION ACCURACY REPORT")
            print(f"{'=' * 60}")

        # LOW CONFIDENCE (< 0.4)
        print(f"\n  LOW CONFIDENCE (< 0.4):")
        key = ("low", True)
        d = self.categories[key]
        print(
            f"    Predicted HIGH vol:  {self.accuracy(key):5.1f}% correct "
            f"({d['correct']}/{d['total']}, actual_high={d['actual_high_vol']})"
        )

        key = ("low", False)
        d = self.categories[key]
        print(
            f"    Predicted LOW vol:   {self.accuracy(key):5.1f}% correct "
            f"({d['correct']}/{d['total']}, actual_high={d['actual_high_vol']})"
        )

        # MEDIUM CONFIDENCE (0.4 - 0.6)
        print(f"\n  MEDIUM CONFIDENCE (0.4 - 0.6):")
        key = ("med", True)
        d = self.categories[key]
        print(
            f"    Predicted HIGH vol:  {self.accuracy(key):5.1f}% correct "
            f"({d['correct']}/{d['total']}, actual_high={d['actual_high_vol']})"
        )

        key = ("med", False)
        d = self.categories[key]
        print(
            f"    Predicted LOW vol:   {self.accuracy(key):5.1f}% correct "
            f"({d['correct']}/{d['total']}, actual_high={d['actual_high_vol']})"
        )

        # HIGH CONFIDENCE (>= 0.6)
        print(f"\n  HIGH CONFIDENCE (>= 0.6):")
        key = ("high", True)
        d = self.categories[key]
        print(
            f"    Predicted HIGH vol:  {self.accuracy(key):5.1f}% correct "
            f"({d['correct']}/{d['total']}, actual_high={d['actual_high_vol']})"
        )

        key = ("high", False)
        d = self.categories[key]
        print(
            f"    Predicted LOW vol (BLOCKING): {self.accuracy(key):5.1f}% correct "
            f"({d['correct']}/{d['total']}, actual_high={d['actual_high_vol']})"
        )

        key = ("low", False)
        d = self.categories[key]
        print(
            f"    Predicted LOW vol:   {self.accuracy(key):5.1f}% correct "
            f"({d['correct']}/{d['total']}, actual_high={d['actual_high_vol']})"
        )

        # MEDIUM CONFIDENCE (0.5 - 0.7)
        print(f"\n  MEDIUM CONFIDENCE (0.5 - 0.7):")
        key = ("med", True)
        d = self.categories[key]
        print(
            f"    Predicted HIGH vol:  {self.accuracy(key):5.1f}% correct "
            f"({d['correct']}/{d['total']}, actual_high={d['actual_high_vol']})"
        )

        key = ("med", False)
        d = self.categories[key]
        print(
            f"    Predicted LOW vol:   {self.accuracy(key):5.1f}% correct "
            f"({d['correct']}/{d['total']}, actual_high={d['actual_high_vol']})"
        )

        # HIGH CONFIDENCE (>= 0.7)
        print(f"\n  HIGH CONFIDENCE (>= 0.7):")
        key = ("high", True)
        d = self.categories[key]
        print(
            f"    Predicted HIGH vol:  {self.accuracy(key):5.1f}% correct "
            f"({d['correct']}/{d['total']}, actual_high={d['actual_high_vol']})"
        )

        key = ("high", False)
        d = self.categories[key]
        print(
            f"    Predicted LOW vol (BLOCKING): {self.accuracy(key):5.1f}% correct "
            f"({d['correct']}/{d['total']}, actual_high={d['actual_high_vol']})"
        )

        # Summary interpretation
        print(f"\n  INTERPRETATION:")
        blocking_key = ("high", False)
        blocking_data = self.categories[blocking_key]
        if blocking_data["total"] > 0:
            blocking_accuracy = self.accuracy(blocking_key)
            if blocking_accuracy >= 70:
                print(f"    ✓ Blocking is RELIABLE ({blocking_accuracy:.1f}% accurate)")
            elif blocking_accuracy >= 50:
                print(
                    f"    ~ Blocking is UNCERTAIN ({blocking_accuracy:.1f}% accurate)"
                )
            else:
                print(
                    f"    ✗ Blocking is UNRELIABLE ({blocking_accuracy:.1f}% accurate)"
                )

            # Check if it predicted LOW vol correctly (no high vol occurred)
            if blocking_data["actual_high_vol"] == 0:
                print(f"      → When blocking, vol stayed low (no false blocks)")
            else:
                false_block_rate = (
                    (blocking_data["total"] - blocking_data["correct"])
                    / blocking_data["total"]
                    * 100
                )
                print(
                    f"      → False block rate: {false_block_rate:.1f}% (blocked but vol went high)"
                )
        else:
            print(f"    No high-confidence blocking predictions yet")

    def summary_stats(self) -> Dict:
        """Return summary statistics."""
        total = sum(d["total"] for d in self.categories.values())
        total_correct = sum(d["correct"] for d in self.categories.values())

        return {
            "total_predictions": total,
            "total_correct": total_correct,
            "overall_accuracy": total_correct / total * 100 if total > 0 else 0,
            "high_conf_blocking_accuracy": self.accuracy(("high", False)),
            "high_conf_blocking_count": self.categories[("high", False)]["total"],
        }


def analyze_model_accuracy(
    y_true: np.ndarray, y_prob: np.ndarray, model_name: str = ""
):
    """Analyze model predictions by confidence level and type."""
    tracker = PredictionAccuracyTracker()

    # Calculate confidence (distance from 0.5)
    confidence = np.abs(y_prob - 0.5) * 2
    y_pred = (y_prob >= 0.5).astype(int)
    actual_high_vol = y_true == 1

    # Record each prediction
    for i in range(len(y_true)):
        tracker.record(y_prob[i], confidence[i], actual_high_vol[i])

    # Print detailed report
    tracker.print_report(model_name)

    # Also print blocking accuracy at each confidence level
    print("\n  BLOCKING ACCURACY (Predicting LOW vol) by Confidence Threshold:")
    print("  " + "-" * 60)

    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    for thresh in thresholds:
        # Filter predictions that predicted LOW vol (prob < 0.5)
        low_vol_pred_mask = y_prob < 0.5
        high_conf_mask = confidence >= thresh
        combined_mask = low_vol_pred_mask & high_conf_mask

        if combined_mask.sum() > 0:
            # Check how many were actually low vol (correct)
            predicted_low_was_correct = y_pred[combined_mask] == y_true[combined_mask]
            accuracy = predicted_low_was_correct.mean() * 100

            # How many actually had high vol (false blocks)
            false_blocks = actual_high_vol[combined_mask].sum()
            total = combined_mask.sum()

            print(
                f"    conf >= {thresh:.0%}: {accuracy:5.1f}% accurate ({total:4d} signals, {int(false_blocks)} false blocks)"
            )
        else:
            print(f"    conf >= {thresh:.0%}: No predictions")

    # Find best threshold for blocking
    best_thresh = 0
    best_accuracy = 0
    for thresh in thresholds:
        low_vol_pred_mask = y_prob < 0.5
        high_conf_mask = confidence >= thresh
        combined_mask = low_vol_pred_mask & high_conf_mask

        if combined_mask.sum() >= 10:  # At least 10 samples
            predicted_low_was_correct = y_pred[combined_mask] == y_true[combined_mask]
            accuracy = predicted_low_was_correct.mean() * 100
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_thresh = thresh

    if best_thresh > 0:
        print(
            f"\n  BEST threshold for blocking: {best_thresh:.0%} ({best_accuracy:.1f}% accuracy)"
        )

    return tracker


# ============================================================
# CONFIG
# ============================================================
BYBIT_API_URL = "https://api.bybit.com"
# Override with environment variable: export SYMBOL=FARTCOINUSDT
import os

SYMBOL = os.environ.get("SYMBOL", "EULUSDT")
INTERVAL = "15"  # 15min candles for granular data
VOLATILITY_THRESHOLD_PCT = 1.5  # 1.5% range = high volatility
LOOKAHEAD_HOURS = 1  # Predict next 1 hour instead of 2
TRAIN_START_DATE = "2024-01-01"


# Model paths auto-generated based on symbol
def get_model_path(prefix):
    symbol_lower = SYMBOL.lower().replace("usdt", "")
    return f"{symbol_lower}_model_weights_v2.pt"


def get_scaler_path():
    symbol_lower = SYMBOL.lower().replace("usdt", "")
    return f"{symbol_lower}_scaler_v2.pkl"


def get_config_path():
    symbol_lower = SYMBOL.lower().replace("usdt", "")
    return f"{symbol_lower}_feature_config_v2.pkl"


MODEL_PATH = get_model_path("nn")
SCALER_PATH = get_scaler_path()
FEATURE_CONFIG_PATH = get_config_path()
DATA_CACHE_PATH = f"{SYMBOL.lower()}_candles.csv"  # Cache fetched candles

# Hyperparameters
HIDDEN_DIM = 256
DROPOUT = 0.4  # Increased for more regularization
LEARNING_RATE = 0.0005
BATCH_SIZE = 32
EPOCHS = 200
EARLY_STOP_PATIENCE = 200
WEIGHT_DECAY = 0.01  # L2 regularization


# ============================================================
# DATA FETCHING
# ============================================================
def fetch_candles(
    symbol: str, interval: str, start_time: str, limit: int = 1000
) -> List[Dict]:
    """Fetch historical candles from Bybit with retry logic."""
    import time

    url = f"{BYBIT_API_URL}/v5/market/kline"
    params = {
        "category": "linear",
        "symbol": symbol,
        "interval": interval,
        "startTime": int(datetime.fromisoformat(start_time).timestamp() * 1000),
        "limit": limit,  # Increased from 200 to 1000
    }

    # Retry logic for rate limiting
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # Rate limiting: sleep before request
            time.sleep(0.2 + attempt * 0.5)  # 200ms, 700ms, 1200ms

            response = requests.get(url, params=params, timeout=30)
            data = response.json()

            if data.get("retCode") == 0:
                return data["result"]["list"]
            elif "rate limit" in data.get("retMsg", "").lower():
                # Rate limited - retry with backoff
                print(f"Rate limited, retrying ({attempt + 1}/{max_retries})...")
                time.sleep(2**attempt)  # 1s, 2s, 4s
                continue
            else:
                raise Exception(f"API Error: {data.get('retMsg')}")

        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                print(f"Request failed: {e}, retrying...")
                time.sleep(2**attempt)
                continue
            raise

    raise Exception("Max retries exceeded for rate limiting")


def fetch_recent_candles(
    symbol: str = SYMBOL,
    interval: str = INTERVAL,
    hours_back: int = 168,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch last N hours of candles. Uses cache if available."""
    import os

    cache_file = f"{symbol}_{interval}_{hours_back}h.csv"

    # Try loading from cache
    if use_cache and os.path.exists(cache_file):
        print(f"  Loading cached data from {cache_file}")
        df = pd.read_csv(cache_file)
        # Convert timestamp back to datetime
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        print(f"  Loaded {len(df)} candles from cache")
        return df

    # Fetch from API
    end_time = datetime.now()
    start_time = end_time - timedelta(hours=hours_back)
    all_candles = []
    request_count = 0
    max_candles = hours_back * 4  # 4 candles per hour (15-min intervals)
    prev_last_ts = None

    while start_time < end_time and len(all_candles) < max_candles:
        candles = fetch_candles(symbol, interval, start_time.isoformat(), 1000)
        if not candles:
            break

        all_candles.extend(candles)
        request_count += 1

        # Progress logging every 10 requests
        if request_count % 10 == 0:
            print(
                f"  Fetched {len(all_candles)}/{max_candles} candles ({request_count} requests)..."
            )

        # Move start time forward
        start_time = datetime.fromtimestamp(int(candles[-1][0]) / 1000) + timedelta(
            minutes=15
        )

    print(
        f"  Total: {len(all_candles)} candles in {request_count} requests (target: {max_candles})"
    )

    # Convert to DataFrame (pandas infers columns from data structure)
    df = pd.DataFrame(all_candles)
    df.columns = ["timestamp", "open", "high", "low", "close", "volume", "turnover"]

    # Convert types - handle large timestamps safely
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

    # Save to cache
    print(f"  Saving {len(df)} candles to cache: {cache_file}")
    df.to_csv(cache_file, index=False)

    return df


# ============================================================
# FEATURE ENGINEERING
# ============================================================
def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create time and price features for the model."""
    df = df.copy()

    # === TIME FEATURES ===
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["day_of_month"] = df["timestamp"].dt.day
    df["week_of_year"] = df["timestamp"].dt.isocalendar().week
    df["month"] = df["timestamp"].dt.month

    # Cyclical encoding for time features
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

    # Time-based flags
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_month_start"] = (df["day_of_month"] <= 5).astype(int)
    df["is_month_end"] = (df["day_of_month"] >= 25).astype(int)
    df["is_friday"] = (df["day_of_week"] == 4).astype(int)
    df["is_monday"] = (df["day_of_week"] == 0).astype(int)

    # === PRICE FEATURES ===
    # Returns
    df["returns"] = df["close"].pct_change()
    df["log_returns"] = np.log(df["close"] / df["close"].shift(1))

    # Volatility (rolling std of returns)
    for window in [4, 8, 16, 32]:  # 1h, 2h, 4h, 8h
        df[f"volatility_{window}"] = df["returns"].rolling(window).std()

    # Range (high - low) as % of close
    df["range"] = (df["high"] - df["low"]) / df["close"] * 100

    for window in [4, 8, 16, 32]:
        df[f"range_{window}"] = df["range"].rolling(window).mean()

    # Moving averages
    for window in [8, 16, 32]:
        df[f"sma_{window}"] = df["close"].rolling(window).mean()
        df[f"close_to_sma_{window}"] = (
            (df["close"] - df[f"sma_{window}"]) / df[f"sma_{window}"] * 100
        )

    # Momentum
    for window in [4, 8, 16]:
        df[f"momentum_{window}"] = df["close"] / df["close"].shift(window) - 1

    # Volume features
    df["volume_ma_8"] = df["volume"].rolling(8).mean()
    df["volume_ratio"] = df["volume"] / df["volume_ma_8"]

    # Gap up/down
    df["gap"] = (df["open"] - df["close"].shift(1)) / df["close"].shift(1) * 100

    # Body and wick analysis
    df["body"] = abs(df["close"] - df["open"]) / df["close"] * 100
    df["upper_wick"] = (
        (df["high"] - df[["open", "close"]].max(axis=1)) / df["close"] * 100
    )
    df["lower_wick"] = (
        (df[["open", "close"]].min(axis=1) - df["low"]) / df["close"] * 100
    )

    # === NEW FEATURES ===
    # Rolling returns
    df["returns_8"] = df["close"].pct_change(8)
    df["returns_std"] = df["returns"].rolling(8).std()

    # ATR (Average True Range) - more robust volatility measure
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

    # === NEW FEATURES FOR PREDICTING BIG MOVES ===

    # Volume spike detection - sudden volume increases often precede big moves
    df["volume_std_16"] = df["volume"].rolling(16).std()
    df["volume_zscore"] = (df["volume"] - df["volume_ma_8"]) / (
        df["volume_std_16"] + 1e-10
    )
    df["volume_spike"] = (df["volume_ratio"] > 2.0).astype(int)

    # Consecutive direction - momentum building
    df["up_candle"] = (df["close"] > df["open"]).astype(int)
    df["down_candle"] = (df["close"] < df["open"]).astype(int)
    df["consecutive_up"] = df["up_candle"].rolling(4).sum()
    df["consecutive_down"] = df["down_candle"].rolling(4).sum()

    # Range expansion - volatility increasing
    df["range_4_ma"] = df["range"].rolling(4).mean()
    df["range_16_ma"] = df["range"].rolling(16).mean()
    df["range_expansion"] = df["range_4_ma"] / (df["range_16_ma"] + 1e-10)

    # RSI-like momentum (simplified)
    df["gain"] = df["close"].diff().clip(lower=0)
    df["loss"] = (-df["close"].diff()).clip(lower=0)
    df["avg_gain"] = df["gain"].rolling(8).mean()
    df["avg_loss"] = df["loss"].rolling(8).mean()
    df["rs"] = df["avg_gain"] / (df["avg_loss"] + 1e-10)
    df["rsi"] = 100 - (100 / (1 + df["rs"]))

    # Bollinger position - price relative to bands
    df["sma_16"] = df["close"].rolling(16).mean()
    df["std_16"] = df["close"].rolling(16).std()
    df["upper_band"] = df["sma_16"] + 2 * df["std_16"]
    df["lower_band"] = df["sma_16"] - 2 * df["std_16"]
    df["bollinger_position"] = (df["close"] - df["lower_band"]) / (
        df["upper_band"] - df["lower_band"] + 1e-10
    )

    # ATR ratio - current ATR vs historical
    df["atr_16"] = df["atr"].rolling(16).mean()
    df["atr_ratio"] = df["atr"] / (df["atr_16"] + 1e-10)

    # High-low spread (proxy for spread)
    df["hl_spread"] = (df["high"] - df["low"]) / df["close"] * 100

    # Returns acceleration
    df["returns_4"] = df["close"].pct_change(4)
    df["returns_accel"] = df["returns_4"] - df["returns"].rolling(4).mean()

    # Volume-weighted price trend
    df["vwap_approx"] = (df["close"] * df["volume"]).rolling(8).sum() / (
        df["volume"].rolling(8).sum() + 1e-10
    )
    df["price_vs_vwap"] = (df["close"] - df["vwap_approx"]) / df["vwap_approx"] * 100

    # Clean up intermediate columns
    drop_cols = ["gain", "loss", "avg_gain", "avg_loss", "rs", "tr"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    return df


def create_labels(
    df: pd.DataFrame,
    lookahead_hours: int = LOOKAHEAD_HOURS,
    threshold: float = VOLATILITY_THRESHOLD_PCT,
) -> pd.Series:
    """Create binary labels: 1 if next N hours have high volatility, 0 otherwise."""
    # Calculate future range (lookahead)
    lookahead_bars = lookahead_hours * 4  # 4 bars per hour (15min intervals)

    future_high = df["high"].shift(-lookahead_bars).rolling(lookahead_bars).max()
    future_low = df["low"].shift(-lookahead_bars).rolling(lookahead_bars).min()

    future_range = (future_high - future_low) / df["close"] * 100

    # Binary label
    labels = (future_range >= threshold).astype(int)

    return labels


# ============================================================
# MODEL
# ============================================================
class VolatilityPredictor(nn.Module):
    """Deeper neural network for volatility prediction with residual connections."""

    def __init__(
        self, input_dim: int, hidden_dim: int = HIDDEN_DIM, dropout: float = DROPOUT
    ):
        super().__init__()

        # Input layer
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Hidden layer 1
        self.hidden1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Hidden layer 2
        self.hidden2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Hidden layer 3
        self.hidden3 = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.BatchNorm1d(hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )

        # Output layer
        self.output = nn.Linear(hidden_dim // 4, 1)

    def forward(self, x):
        x = self.input_layer(x)
        x = self.hidden1(x)
        x = self.hidden2(x)
        x = self.hidden3(x)
        x = self.output(x)
        return x


class VolatilityModel:
    """Wrapper class for training and inference."""

    def __init__(self, feature_columns: List[str]):
        self.feature_columns = feature_columns
        self.model: Optional[nn.Module] = None
        self.scaler: Optional[Any] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def save(self, model_path: str = MODEL_PATH, scaler_path: str = SCALER_PATH):
        """Save model weights and scaler."""
        if self.model is not None:
            torch.save(self.model.state_dict(), model_path)
        else:
            print("Warning: Model is None, skipping save")

        if self.scaler is not None:
            with open(scaler_path, "wb") as f:
                pickle.dump(self.scaler, f)

        # Save feature config
        with open(FEATURE_CONFIG_PATH, "wb") as f:
            pickle.dump({"feature_columns": self.feature_columns}, f)

        print(f"Model saved to {model_path}")

    def load(self, model_path: str = MODEL_PATH, scaler_path: str = SCALER_PATH):
        """Load model weights and scaler."""
        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        if state_dict is not None and self.model is not None:
            self.model.load_state_dict(state_dict)
            self.model.eval()

        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        print(f"Model loaded from {model_path}")

    def predict(self, features: np.ndarray) -> Tuple[float, float]:
        """Predict volatility confidence.

        Returns:
            Tuple of (probability_high_volatility, confidence)
        """
        if self.scaler is None or self.model is None:
            return 0.5, 0.0

        # Scale
        features_scaled = self.scaler.transform(features)

        # Convert to tensor
        x = torch.FloatTensor(features_scaled).unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            logits = self.model(x)
            prob = torch.sigmoid(logits).item()

        # Confidence: how far from 0.5 (uncertainty)
        confidence = abs(prob - 0.5) * 2  # 0 = uncertain, 1 = confident

        return prob, confidence


def train_model(
    df: pd.DataFrame, feature_columns: List[str], save_path: str = MODEL_PATH
):
    """Train the volatility predictor model."""

    # Remove NaN rows
    df = df.dropna(subset=feature_columns + ["label"]).reset_index(drop=True)

    print(f"Training samples: {len(df)}")
    label_array = df["label"].values.astype(np.float64)
    pos_ratio = label_array.mean()
    print(f"Positive class ratio: {pos_ratio:.2%}")

    # Prepare data
    X = df[feature_columns].values
    y = df["label"].values

    # Scale features
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/val split
    split_idx = int(len(X_scaled) * 0.8)
    X_train, X_val = X_scaled[:split_idx], X_scaled[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val).unsqueeze(1)

    # DataLoaders
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VolatilityPredictor(input_dim=len(feature_columns)).to(device)

    # Loss and optimizer
    # Use weighted loss for imbalanced classes - boost high-vol predictions
    y_train_np = np.array(y_train, dtype=np.float64)
    pos_count = y_train_np.sum()
    neg_count = len(y_train_np) - pos_count

    # Apply class weighting with multiplier to boost high-vol predictions
    CLASS_WEIGHT_MULT = 1.5  # Boost high-vol class by 1.5x
    if pos_count > 0:
        pos_weight_val = (neg_count / pos_count) * CLASS_WEIGHT_MULT
    else:
        pos_weight_val = 1.0

    pos_weight = torch.tensor([pos_weight_val], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    # Training loop
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t.to(device))
            val_loss = criterion(val_outputs, y_val_t.to(device)).item()

            # Calculate accuracy
            val_preds = (torch.sigmoid(val_outputs) > 0.5).float()
            val_acc = (val_preds == y_val_t.to(device)).float().mean().item()

        scheduler.step(val_loss)

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%}"
            )

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    # Load best model
    try:
        state_dict = torch.load(save_path, map_location=device, weights_only=True)
        if state_dict is not None:
            model.load_state_dict(state_dict)
            print("Loaded best model weights")
    except Exception as e:
        print(f"Warning: Could not load best model weights: {e}")
        # Keep the current model state (best weights already saved during training)

    return model, scaler


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 60)
    print(f"VOLATILITY OBSERVER MODEL TRAINING - {SYMBOL}")
    print("=" * 60)
    print(f"\nSymbol: {SYMBOL}")
    print(f"Model output: {MODEL_PATH}")
    print(f"Scaler output: {SCALER_PATH}")
    print(f"Config output: {FEATURE_CONFIG_PATH}")

    # Check for CUDA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Fetch data - use larger hours_back for more training samples
    print("\n[1/4] Fetching historical data from Bybit...")
    print(
        "  (Fetching maximum available 15-min candles, this may take several minutes...)"
    )
    df = fetch_recent_candles(hours_back=200000)  # Try to fetch as much as possible
    print(f"  Fetched {len(df)} candles")

    # Create features
    print("\n[2/4] Creating features...")
    df = create_features(df)

    # Define feature columns - all features for model
    feature_columns = [
        # Time features (cyclical)
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "dom_sin",
        "dom_cos",
        "woy_sin",
        "woy_cos",
        "month_sin",
        "month_cos",
        # Time flags
        "is_weekend",
        "is_month_start",
        "is_month_end",
        "is_friday",
        "is_monday",
        # Volatility features
        "volatility_4",
        "volatility_8",
        "range_4",
        "range_8",
        "close_to_sma_8",
        "momentum_4",
        "momentum_8",
        # Volume features
        "volume_ratio",
        # Candle features
        "gap",
        "body",
        "upper_wick",
        "lower_wick",
        # Price action features
        "returns",
        "returns_8",
        "returns_std",
        "atr",
        "atr_pct",
        "volume_std",
        "high_low_ratio",
        "close_position",
        # New features for big moves
        "volume_zscore",
        "volume_spike",
        "consecutive_up",
        "consecutive_down",
        "range_expansion",
        "rsi",
        "bollinger_position",
        "atr_ratio",
        "hl_spread",
        "returns_accel",
        "price_vs_vwap",
    ]

    # Create labels
    df["label"] = create_labels(
        df, lookahead_hours=LOOKAHEAD_HOURS, threshold=VOLATILITY_THRESHOLD_PCT
    )

    # Drop rows with NaN in features
    df = df.dropna(subset=feature_columns).reset_index(drop=True)

    print(f"Training samples after preprocessing: {len(df)}")
    print(f"Feature columns: {feature_columns}")

    # Train model
    print("\n[3/4] Training model...")
    model, scaler = train_model(df, feature_columns)

    # ============================================================
    # NEURAL NETWORK EVALUATION WITH BETTER METRICS
    # ============================================================
    print("\n[Bonus] Evaluating Neural Network with confidence metrics...")
    from sklearn.model_selection import KFold

    X = df[feature_columns].values
    y = df["label"].values.astype(np.float64)

    X_scaled = scaler.transform(X)
    X_tensor = torch.FloatTensor(X_scaled)
    y_tensor = torch.FloatTensor(y).unsqueeze(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tensor = X_tensor.to(device)
    y_tensor = y_tensor.to(device)

    # 5-fold cross-validation for NN
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    nn_preds = np.zeros(len(y))

    for train_idx, val_idx in kf.split(X_scaled):
        X_train_t = X_tensor[train_idx]
        y_train_t = y_tensor[train_idx]
        X_val_t = X_tensor[val_idx]

        # Create fresh model for each fold
        fold_model = VolatilityPredictor(input_dim=len(feature_columns)).to(device)
        criterion = torch.nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(
            fold_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )

        # Quick training (20 epochs per fold for speed)
        fold_model.train()
        for _ in range(20):
            optimizer.zero_grad()
            out = fold_model(X_train_t)
            loss = criterion(out, y_train_t)
            loss.backward()
            optimizer.step()

        # Predict
        fold_model.eval()
        with torch.no_grad():
            logits = fold_model(X_val_t)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            nn_preds[val_idx] = probs

    nn_pred = (nn_preds > 0.5).astype(int)
    nn_confidence = np.abs(nn_preds - 0.5) * 2

    nn_overall_acc = (nn_pred == y).mean()
    print(f"  NN Overall Accuracy: {nn_overall_acc:.2%}")

    print("\n  NN Accuracy by confidence threshold:")
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        mask = nn_confidence >= threshold
        if int(mask.sum()) > 0:
            acc = (nn_pred[mask] == y[mask]).mean()
            print(
                f"    >= {threshold:.0%} confidence: {acc:.2%} ({int(mask.sum())} samples)"
            )

    print("\n  NN Accuracy by actual class:")
    nn_high_vol_mask = y == 1
    nn_low_vol_mask = y == 0
    nn_high_vol_acc = (nn_pred[nn_high_vol_mask] == y[nn_high_vol_mask]).mean()
    nn_low_vol_acc = (nn_pred[nn_low_vol_mask] == y[nn_low_vol_mask]).mean()
    print(
        f"    High volatility (positive): {nn_high_vol_acc:.2%} ({int(nn_high_vol_mask.sum())} samples)"
    )
    print(
        f"    Low volatility (negative): {nn_low_vol_acc:.2%} ({int(nn_low_vol_mask.sum())} samples)"
    )

    # ============================================================
    # LOGISTIC REGRESSION BASELINE WITH COMPREHENSIVE ACCURACY TRACKING
    # ============================================================
    print("\n" + "=" * 60)
    print("  LOGISTIC REGRESSION EVALUATION")
    print("=" * 60)

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict

    X_lr = df[feature_columns].values
    y_lr = df["label"].values

    lr_model = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.1)

    # Fit on full dataset for saving
    lr_model.fit(X_lr, y_lr)

    # Get cross-validated probability predictions
    y_proba = cross_val_predict(lr_model, X_lr, y_lr, cv=5, method="predict_proba")
    y_pred = (y_proba[:, 1] > 0.5).astype(int)

    # Calculate confidence (distance from 0.5)
    confidence = np.abs(y_proba[:, 1] - 0.5) * 2  # 0=uncertain, 1=confident

    # Overall accuracy
    overall_acc = (y_pred == y_lr).mean()
    print(f"\n  Overall Accuracy: {overall_acc:.2%}")
    print(f"  Total samples: {len(y_lr)}")

    # Analyze with detailed accuracy tracker
    lr_tracker = analyze_model_accuracy(y_lr, y_proba[:, 1], "LOGISTIC REGRESSION")

    lr_path = MODEL_PATH.replace(".pt", "_lr.pkl")
    with open(lr_path, "wb") as f:
        pickle.dump(lr_model, f)
    print(f"  LR model saved to: {lr_path}")

    # ============================================================
    # RANDOM FOREST
    # ============================================================
    print("\n" + "=" * 60)
    print("  RANDOM FOREST EVALUATION")
    print("=" * 60)

    X_train = X_lr
    y_train_val = y_lr

    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    rf_model.fit(X_train, y_train_val)

    # Cross-validated predictions
    rf_proba = cross_val_predict(rf_model, X_lr, y_lr, cv=5, method="predict_proba")
    rf_pred = (rf_proba[:, 1] > 0.5).astype(int)
    rf_confidence = np.abs(rf_proba[:, 1] - 0.5) * 2

    rf_overall_acc = (rf_pred == y_lr).mean()
    print(f"\n  Overall Accuracy: {rf_overall_acc:.2%}")

    # Detailed accuracy tracking
    rf_tracker = analyze_model_accuracy(y_lr, rf_proba[:, 1], "RANDOM FOREST")

    rf_path = MODEL_PATH.replace(".pt", "_rf.pkl")
    with open(rf_path, "wb") as f:
        pickle.dump(rf_model, f)
    print(f"  RF model saved to: {rf_path}")

    # ============================================================
    # GRADIENT BOOSTING
    # ============================================================
    print("\n" + "=" * 60)
    print("  GRADIENT BOOSTING EVALUATION")
    print("=" * 60)

    gb_model = GradientBoostingClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
    )

    gb_model.fit(X_train, y_train_val)

    gb_proba = cross_val_predict(gb_model, X_lr, y_lr, cv=5, method="predict_proba")
    gb_pred = (gb_proba[:, 1] > 0.5).astype(int)
    gb_confidence = np.abs(gb_proba[:, 1] - 0.5) * 2

    gb_overall_acc = (gb_pred == y_lr).mean()
    print(f"\n  Overall Accuracy: {gb_overall_acc:.2%}")

    # Detailed accuracy tracking
    gb_tracker = analyze_model_accuracy(y_lr, gb_proba[:, 1], "GRADIENT BOOSTING")

    gb_path = MODEL_PATH.replace(".pt", "_gb.pkl")
    with open(gb_path, "wb") as f:
        pickle.dump(gb_model, f)
    print(f"  GB model saved to: {gb_path}")

    # ============================================================
    # MODEL COMPARISON SUMMARY
    # ============================================================
    print("\n" + "=" * 60)
    print("  BLOCKING RELIABILITY COMPARISON")
    print("=" * 60)
    print("\n  Which model is best at predicting LOW vol (for blocking)?")
    print("\n  Model              | High-Conf Blocking Accuracy | # of Block Signals")
    print("  " + "-" * 65)

    models_data = [
        ("Logistic Regression", lr_tracker),
        ("Random Forest", rf_tracker),
        ("Gradient Boosting", gb_tracker),
    ]

    best_model = None
    best_accuracy = 0

    for name, tracker in models_data:
        stats = tracker.summary_stats()
        acc = stats["high_conf_blocking_accuracy"]
        count = stats["high_conf_blocking_count"]
        marker = " ← BEST" if acc > best_accuracy and count > 0 else ""
        print(f"  {name:<20} | {acc:5.1f}%{'':<18} | {count:>5}{marker}")
        if acc > best_accuracy and count > 0:
            best_accuracy = acc
            best_model = name

    if best_model:
        print(f"\n  Recommendation: Use {best_model} for blocking trades")
        if best_accuracy >= 70:
            print(f"  → Blocking is RELIABLE ({best_accuracy:.1f}% accuracy)")
        elif best_accuracy >= 50:
            print(f"  → Blocking is UNCERTAIN ({best_accuracy:.1f}% accuracy)")
        else:
            print(f"  → Blocking may not be effective ({best_accuracy:.1f}% accuracy)")

    # Save
    print("\n[4/4] Saving model...")
    torch.save(model.state_dict(), MODEL_PATH)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(FEATURE_CONFIG_PATH, "wb") as f:
        pickle.dump({"feature_columns": feature_columns}, f)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Scaler saved to: {SCALER_PATH}")
    print(f"Feature config saved to: {FEATURE_CONFIG_PATH}")


if __name__ == "__main__":
    main()
