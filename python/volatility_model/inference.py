"""
Volatility Observer Model Inference
Predicts volatility confidence for upcoming hours.
"""

import pickle
import sys
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

# Paths (relative to python folder)
MODEL_PATH = "volatility_model/sol_model_weights.pt"
SCALER_PATH = "volatility_model/sol_scaler.pkl"
FEATURE_CONFIG_PATH = "volatility_model/sol_feature_config.pkl"

# API
BYBIT_API_URL = "https://api.bybit.com"
SYMBOL = "SOLUSDT"
INTERVAL = "15"


# Feature calculation (must match training)
def calculate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate features for prediction."""
    df = df.copy()

    # Time features (cyclical)
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Returns
    df["returns"] = df["close"].pct_change()

    # Volatility
    for window in [4, 8, 16, 32]:
        df[f"volatility_{window}"] = df["returns"].rolling(window).std()

    # Range
    df["range"] = (df["high"] - df["low"]) / df["close"] * 100
    for window in [4, 8, 16, 32]:
        df[f"range_{window}"] = df["range"].rolling(window).mean()

    # SMAs
    for window in [8, 16, 32]:
        df[f"sma_{window}"] = df["close"].rolling(window).mean()
        df[f"close_to_sma_{window}"] = (
            (df["close"] - df[f"sma_{window}"]) / df[f"sma_{window}"] * 100
        )

    # Momentum
    for window in [4, 8, 16]:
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

    return df


def fetch_latest_candles(hours_back: int = 48) -> pd.DataFrame:
    """Fetch latest candles from Bybit."""
    url = f"{BYBIT_API_URL}/v5/market/kline"
    start_time = int((datetime.now() - timedelta(hours=hours_back)).timestamp() * 1000)

    all_candles = []
    while start_time < int(datetime.now().timestamp() * 1000):
        params = {
            "category": "linear",
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "startTime": start_time,
            "limit": 200,
        }

        response = requests.get(url, params=params, timeout=30)
        data = response.json()

        if data.get("retCode") != 0:
            raise Exception(f"API Error: {data.get('retMsg')}")

        candles = data["result"]["list"]
        if not candles:
            break

        all_candles.extend(candles)
        start_time = int(candles[-1][0]) + 15000

    # Convert to DataFrame (pandas infers columns from data structure)
    df = pd.DataFrame(all_candles)
    df.columns = ["timestamp", "open", "high", "low", "close", "volume", "turnover"]

    for col in ["open", "high", "low", "close", "volume", "turnover"]:
        df[col] = df[col].astype(float)

    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="ms")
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
    """Observer that predicts volatility confidence."""

    def __init__(self, model_dir: str = "volatility_model"):
        self.model_dir = model_dir
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(self) -> bool:
        """Load model and scaler."""
        import os

        model_path = os.path.join(self.model_dir, "model_weights.pt")
        scaler_path = os.path.join(self.model_dir, "scaler.pkl")
        config_path = os.path.join(self.model_dir, "feature_config.pkl")

        if not all(os.path.exists(p) for p in [model_path, scaler_path, config_path]):
            print("Model files not found. Run train.py first.", file=sys.stderr)
            return False

        # Load config
        with open(config_path, "rb") as f:
            config = pickle.load(f)
            self.feature_columns = config["feature_columns"]

        # Load scaler
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        # Load model
        try:
            self.model = VolatilityPredictor(len(self.feature_columns)).to(self.device)
            state_dict = torch.load(
                model_path, map_location=self.device, weights_only=True
            )
            self.model.load_state_dict(state_dict)
            self.model.eval()
            print(f"VolatilityObserver loaded on {self.device}")
        except Exception as e:
            print(f"Failed to load model: {e}", file=sys.stderr)
            self.model = None
            return False

        return True

    def predict(self) -> Tuple[float, float]:
        """Get volatility prediction for next 1-2 hours.

        Returns:
            Tuple of (probability_high_volatility, confidence)
            - probability: 0-1, chance of high volatility
            - confidence: 0-1, how sure the model is
        """
        if self.model is None or self.scaler is None:
            return 0.5, 0.0

        # Fetch latest data
        df = fetch_latest_candles(hours_back=48)

        # Calculate features
        df = calculate_features(df)

        # Get last row features
        features = df[self.feature_columns].iloc[-1:].values

        # Handle NaN (use 0)
        features = np.nan_to_num(features, nan=0.0)

        # Scale
        if self.scaler is None:
            return 0.5, 0.0
        features_scaled = self.scaler.transform(features)

        # Predict
        if self.model is None:
            return 0.5, 0.0
        x = torch.FloatTensor(features_scaled).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            prob = torch.sigmoid(logits).item()

        # Confidence: how far from uncertain center (0.5)
        confidence = abs(prob - 0.5) * 2

        return prob, confidence

    def should_trade(self, min_confidence: float = 0.3, min_prob: float = 0.5) -> bool:
        """Simple decision: should we trade based on volatility prediction?

        Args:
            min_confidence: Minimum model confidence required
            min_prob: Minimum probability of high volatility

        Returns:
            True if conditions are met
        """
        prob, confidence = self.predict()

        return prob >= min_prob and confidence >= min_confidence


def main():
    """CLI for inference."""
    if len(sys.argv) > 1 and sys.argv[1] == "--predict":
        # Just predict and print
        observer = VolatilityObserver()
        if observer.load():
            prob, conf = observer.predict()
            print(f"{prob:.3f},{conf:.3f}")
        else:
            print("0.500,0.000")
    elif len(sys.argv) > 1 and sys.argv[1] == "--should-trade":
        # Should trade decision
        observer = VolatilityObserver()
        if observer.load():
            result = observer.should_trade()
            print("true" if result else "false")
        else:
            print("false")
    else:
        print("Usage:")
        print("  python inference.py --predict     # Get prob,confidence")
        print("  python inference.py --should-trade # Get true/false")


if __name__ == "__main__":
    main()
