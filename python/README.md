# Volatility Observer

ML-based volatility filter that blocks trade entries during predicted low-volatility periods.

## Overview

The volatility observer uses a trained logistic regression model to predict whether the next hour will have high or low volatility. When low volatility is predicted with high confidence (≥70%), trades are blocked.

## Model Details

- **Algorithm**: Logistic Regression
- **Features**: Rolling statistics on 15-min candles (SOLUSDT)
  - Returns (realized volatility)
  - RSI
  - Bollinger Band position
  - Volume Z-score
  - Price momentum
- **Training Data**: ~350 hours of historical candles
- **Prediction**: `prob < 0.5` AND `confidence ≥ 0.7` → block trades

## Files

| File | Description |
|------|-------------|
| `train.py` | Training script (fetches data, trains model, saves artifacts) |
| `inference.py` | Inference module with VolatilityObserver class |
| `wrapper.py` | Standalone wrapper for Rust integration |
| `sol_model_weights_lr.pkl` | Trained logistic regression model |
| `sol_scaler.pkl` | Feature scaler |
| `sol_feature_config.pkl` | Feature column configuration |

## Running Standalone

```bash
# Initialize and run local predictions
python inference.py --init

# Update with new candle and predict
python inference.py --update <timestamp> <open> <high> <low> <close> <volume>
```

## Integration with Rust

The Rust bot spawns a persistent Python subprocess that loads the model once and keeps it alive for fast predictions. Communication is via stdin/stdout:

```
Rust                      Python (wrapper.py)
  │                             │
  │──── predict ────────────────▶│
  │◀─────────── 0.17,0.66 ──────│
  │                             │
  │──── quit ───────────────────▶│
```

### Signals

- `READY` — Python process initialized and ready
- `0.XXX,0.XXX` — Probability, confidence tuple
- `0.500,0.000` — Error/default response

## Dependencies

```
pandas
numpy
scikit-learn
joblib
requests
```

Install via:
```bash
pip install pandas numpy scikit-learn joblib requests
```

Or use the virtual environment in `.venv/`:
```bash
.venv/Scripts/activate
```

## Training

To retrain the model:

```bash
cd python/volatility_model
python train.py
```

This will:
1. Fetch 350+ hours of SOLUSDT 15-min candles from Bybit
2. Compute volatility labels (high vol = next hour range > 1%)
3. Extract features and train logistic regression
4. Save artifacts to `sol_*.pkl`
