# Quickhyre — End-to-End Time Series Forecasting System

A production-ready forecasting system that trains multiple algorithms, auto-selects the best model per state, and serves predictions via a REST API with a premium dashboard.

## 🏗️ Architecture

```
Quickhyre/
├── app.py                  # Main entry point (CLI)
├── config.py               # Central configuration
├── requirements.txt        # Python dependencies
├── src/
│   ├── data_loader.py      # Data loading, preprocessing, feature engineering
│   ├── models.py           # SARIMA, Prophet, XGBoost, LSTM implementations
│   ├── trainer.py          # Training orchestrator
│   └── api.py              # Flask REST API
├── templates/
│   └── dashboard.html      # Web dashboard
├── models/                 # Saved model artifacts + results JSON
├── logs/                   # Application logs
└── Forecasting Case- Study.xlsx  # Source data
```

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Option 1: Train models then start API
python app.py --train-api

# Option 2: Train only
python app.py --train

# Option 3: Start API only (requires prior training)
python app.py
```

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Dashboard UI |
| GET | `/api/health` | Health check |
| POST | `/api/train` | Trigger training (async) |
| GET | `/api/states` | List all states |
| GET | `/api/forecast/<state>` | 8-week forecast for a state |
| GET | `/api/forecast/all` | All state forecasts |
| GET | `/api/models/<state>` | Model comparison for a state |
| GET | `/api/summary` | Training results summary |

## 🧠 Models Implemented

1. **SARIMA** — Seasonal ARIMA with (1,1,1)(1,1,1,52) configuration
2. **Facebook Prophet** — With US holidays and yearly seasonality
3. **XGBoost** — Gradient boosting with lag/rolling features
4. **LSTM** — Deep learning with 2 LSTM layers + dropout

## 🔧 Feature Engineering

- **Lag features**: t-1, t-2, t-3, t-4, t-7, t-13, t-26
- **Rolling statistics**: Mean & std for 4, 8, 13, 26-week windows
- **Calendar features**: day_of_week, month, week_of_year, quarter, year
- **Holiday flag**: US federal holidays per week
- **Missing data**: Linear interpolation for gaps

## 📊 Model Selection

Best model per state is auto-selected using **RMSE** as the primary metric, with MAE as tiebreaker. The selection is fully automated — no manual intervention needed.
