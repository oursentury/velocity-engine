"""
Volatility Observer Model Training
Predicts if next 1-2 hours will have high volatility/range.
Uses PyTorch for deep learning.
"""

import os
import pickle
import warnings
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
BYBIT_API_URL = "https://api.bybit.com"
SYMBOL = "SOLUSDT"
INTERVAL = "15"  # 15min candles for granular data
VOLATILITY_THRESHOLD_PCT = 2.0  # 2% range = high volatility
LOOKAHEAD_HOURS = 2
TRAIN_START_DATE = "2024-01-01"
MODEL_PATH = "sol_model_weights.pt"
SCALER_PATH = "sol_scaler.pkl"
FEATURE_CONFIG_PATH = "sol_feature_config.pkl"

# Hyperparameters
HIDDEN_DIM = 128
DROPOUT = 0.3
LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 100
EARLY_STOP_PATIENCE = 10


# ============================================================
# DATA FETCHING
# ============================================================
def fetch_candles(
    symbol: str, interval: str, start_time: str, limit: int = 200
) -> List[Dict]:
    """Fetch historical candles from Bybit with retry logic."""
    import time

    url = f"{BYBIT_API_URL}/v5/market/kline"
    params = {
        "category": "linear",
        "symbol": symbol,
        "interval": interval,
        "startTime": int(datetime.fromisoformat(start_time).timestamp() * 1000),
        "limit": limit,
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
    symbol: str = SYMBOL, interval: str = INTERVAL, hours_back: int = 168
) -> pd.DataFrame:
    """Fetch last N hours of candles."""
    start_time = datetime.now() - timedelta(hours=hours_back)
    all_candles = []

    while start_time < datetime.now():
        candles = fetch_candles(symbol, interval, start_time.isoformat(), 200)
        if not candles:
            break

        all_candles.extend(candles)

        # Move start time forward
        start_time = datetime.fromtimestamp(int(candles[-1][0]) / 1000) + timedelta(
            minutes=15
        )

    # Convert to DataFrame (pandas infers columns from data structure)
    df = pd.DataFrame(all_candles)
    df.columns = ["timestamp", "open", "high", "low", "close", "volume", "turnover"]

    # Convert types
    for col in ["open", "high", "low", "close", "volume", "turnover"]:
        df[col] = df[col].astype(float)

    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="ms")
    df = (
        df.drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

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

    # Cyclical encoding for time features
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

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
    """Deep neural network for volatility prediction."""

    def __init__(
        self, input_dim: int, hidden_dim: int = HIDDEN_DIM, dropout: float = DROPOUT
    ):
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
    # Use weighted loss for imbalanced classes
    y_train_np = np.array(y_train, dtype=np.float64)
    pos_count = y_train_np.sum()
    neg_count = len(y_train_np) - pos_count
    if pos_count > 0:
        pos_weight_val = neg_count / pos_count
    else:
        pos_weight_val = 1.0
    pos_weight = torch.tensor([pos_weight_val], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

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
    print("VOLATILITY OBSERVER MODEL TRAINING")
    print("=" * 60)

    # Check for CUDA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Fetch data
    print("\n[1/4] Fetching historical data from Bybit...")
    df = fetch_recent_candles(hours_back=8760)  # 1 year
    print(f"Fetched {len(df)} candles")

    # Create features
    print("\n[2/4] Creating features...")
    df = create_features(df)

    # Define feature columns (exclude raw time columns, use cyclical)
    feature_columns = [
        # Time features (cyclical)
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        # Price/volatility features
        "volatility_4",
        "volatility_8",
        "volatility_16",
        "volatility_32",
        "range_4",
        "range_8",
        "range_16",
        "range_32",
        "close_to_sma_8",
        "close_to_sma_16",
        "close_to_sma_32",
        "momentum_4",
        "momentum_8",
        "momentum_16",
        "volume_ratio",
        "gap",
        "body",
        "upper_wick",
        "lower_wick",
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
