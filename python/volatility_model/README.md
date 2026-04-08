# Volatility Model

ML-based volatility prediction for A.V.E. trading bot.

## Overview

Trains a Random Forest model to predict whether the next 1 hour will have high or low volatility based on 15-minute candles.

**Model performance (SOLUSDT):**
- Blocking accuracy: 66.9% at 50% confidence
- Best for high-volatility symbols

## Usage

### Training a new model

```bash
cd python/volatility_model

# Train for FARTCOINUSDT (high volatility memecoin)
SYMBOL=FARTCOINUSDT python train.py

# Train for TACUSDT
SYMBOL=TACUSDT python train.py

# Train for EULUSDT
SYMBOL=EULUSDT python train.py

# Train for SOLUSDT (default)
python train.py
```

### Training output

The script will:
1. Fetch historical candles from Bybit (may take several minutes)
2. Create features
3. Train Neural Network + Logistic Regression + Random Forest + Gradient Boosting
4. Compare models and recommend the best one for blocking
5. Save models with symbol-specific naming

### Model files

Models are saved with symbol-specific names:
```
fartcoin_model_weights_v2_rf.pkl  # Random Forest (best for blocking)
fartcoin_scaler_v2.pkl
fartcoin_feature_config_v2.pkl
```

### Using trained models

The inference wrapper auto-detects models based on the symbol. When A.V.E. runs with `SYMBOL=FARTCOINUSDT`, it will automatically load:
- `fartcoin_model_weights_v2_rf.pkl`
- `fartcoin_scaler_v2.pkl`
- `fartcoin_feature_config_v2.pkl`

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SYMBOL` | SOLUSDT | Trading pair |
| `INTERVAL` | 15 | Candle interval in minutes |
| `VOLATILITY_THRESHOLD_PCT` | 1.5 | % range to consider "high" volatility |
| `LOOKAHEAD_HOURS` | 1 | How far ahead to predict |

## Blocking Logic

The model predicts `probability` of high volatility:
- `probability < 0.5` AND `confidence >= 0.5` → block trades

This means: "We're confident the market will stay quiet, so don't trade."

## Training Notes

- Requires: torch, scikit-learn, pandas, numpy
- GPU recommended but not required
- Training takes 5-10 minutes for ~2000 candles
- More data = better model (API limits apply)
