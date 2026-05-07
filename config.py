"""
Configuration module for the Forecasting System.
Centralizes all hyperparameters, paths, and settings.
"""
import os

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Forecasting Case- Study.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# Forecasting Parameters
# ──────────────────────────────────────────────
FORECAST_HORIZON = 8          # weeks to forecast
FREQUENCY = "W"               # weekly data
VALIDATION_WEEKS = 8          # last 8 weeks for validation
DATE_COL = "Date"
TARGET_COL = "Total"
STATE_COL = "State"

# ──────────────────────────────────────────────
# Feature Engineering
# ──────────────────────────────────────────────
LAG_FEATURES = [1, 2, 3, 4, 7, 13, 26]   # lag weeks: t-1..t-4, ~quarter, ~half-year
ROLLING_WINDOWS = [4, 8, 13, 26]          # rolling stats windows (weeks)

# ──────────────────────────────────────────────
# Model Hyperparameters
# ──────────────────────────────────────────────

# SARIMA
SARIMA_ORDER = (1, 1, 1)
SARIMA_SEASONAL_ORDER = (1, 1, 1, 52)  # weekly seasonality (52 weeks)

# XGBoost
XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
}

# LSTM
LSTM_PARAMS = {
    "lookback": 12,            # number of past weeks to use as input
    "units": 64,
    "dropout": 0.2,
    "epochs": 100,
    "batch_size": 16,
    "patience": 10,            # early stopping patience
}

# ──────────────────────────────────────────────
# API Settings
# ──────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 5000
API_DEBUG = False

# ──────────────────────────────────────────────
# Evaluation Metrics
# ──────────────────────────────────────────────
EVALUATION_METRICS = ["MAE", "RMSE", "MAPE"]
