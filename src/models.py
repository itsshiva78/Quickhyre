"""
Model Training Module.
Implements SARIMA, Prophet, XGBoost, and LSTM models for time series forecasting.
Each model follows a consistent interface: train → predict → evaluate.
"""
import logging
import warnings
import pickle
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# Helper: Evaluation Metrics
# ──────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute MAE, RMSE, MAPE."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    # Avoid division by zero in MAPE
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.any() else float("inf")
    return {"MAE": round(float(mae), 2), "RMSE": round(float(rmse), 2), "MAPE": round(float(mape), 2)}


# ═══════════════════════════════════════════════
# 1. SARIMA Model
# ═══════════════════════════════════════════════

def train_sarima(train_df: pd.DataFrame, val_df: pd.DataFrame, state: str) -> dict:
    """Train SARIMA model and return predictions + metrics."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    logger.info("[%s] Training SARIMA...", state)
    train_series = train_df.set_index(config.DATE_COL)[config.TARGET_COL]

    try:
        model = SARIMAX(
            train_series,
            order=config.SARIMA_ORDER,
            seasonal_order=config.SARIMA_SEASONAL_ORDER,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fitted = model.fit(disp=False, maxiter=200)
    except Exception as e:
        logger.warning("[%s] SARIMA with seasonal order failed: %s. Falling back to ARIMA.", state, e)
        # Fallback to non-seasonal ARIMA
        model = SARIMAX(
            train_series,
            order=config.SARIMA_ORDER,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fitted = model.fit(disp=False, maxiter=200)

    # Validation predictions
    val_pred = fitted.forecast(steps=len(val_df))
    val_pred = np.maximum(val_pred.values, 0)  # clamp negatives
    metrics = evaluate(val_df[config.TARGET_COL].values, val_pred)

    # Forecast future (re-fit on full data)
    full_series = pd.concat([train_series, val_df.set_index(config.DATE_COL)[config.TARGET_COL]])
    try:
        full_model = SARIMAX(
            full_series,
            order=config.SARIMA_ORDER,
            seasonal_order=config.SARIMA_SEASONAL_ORDER,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=200)
    except Exception:
        full_model = SARIMAX(
            full_series,
            order=config.SARIMA_ORDER,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=200)

    future_pred = full_model.forecast(steps=config.FORECAST_HORIZON)
    future_pred = np.maximum(future_pred.values, 0)

    # Save model
    model_path = os.path.join(config.MODEL_DIR, f"sarima_{state}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(full_model, f)

    logger.info("[%s] SARIMA metrics: %s", state, metrics)
    return {
        "model_name": "SARIMA",
        "metrics": metrics,
        "val_predictions": val_pred.tolist(),
        "future_predictions": future_pred.tolist(),
        "model_path": model_path,
    }


# ═══════════════════════════════════════════════
# 2. Facebook Prophet
# ═══════════════════════════════════════════════

def train_prophet(train_df: pd.DataFrame, val_df: pd.DataFrame, state: str) -> dict:
    """Train Prophet model and return predictions + metrics."""
    from prophet import Prophet

    logger.info("[%s] Training Prophet...", state)

    # Prophet requires columns 'ds' and 'y'
    prophet_train = train_df[[config.DATE_COL, config.TARGET_COL]].rename(
        columns={config.DATE_COL: "ds", config.TARGET_COL: "y"}
    )

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,     # data is weekly aggregated
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10,
    )
    model.add_country_holidays(country_name="US")
    model.fit(prophet_train)

    # Validation predictions
    val_future = val_df[[config.DATE_COL]].rename(columns={config.DATE_COL: "ds"})
    val_forecast = model.predict(val_future)
    val_pred = np.maximum(val_forecast["yhat"].values, 0)
    metrics = evaluate(val_df[config.TARGET_COL].values, val_pred)

    # Refit on full data for future forecasting
    full_df = pd.concat([train_df, val_df], ignore_index=True)
    prophet_full = full_df[[config.DATE_COL, config.TARGET_COL]].rename(
        columns={config.DATE_COL: "ds", config.TARGET_COL: "y"}
    )
    full_model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10,
    )
    full_model.add_country_holidays(country_name="US")
    full_model.fit(prophet_full)

    future_dates = full_model.make_future_dataframe(periods=config.FORECAST_HORIZON, freq=config.FREQUENCY)
    future_forecast = full_model.predict(future_dates)
    future_pred = np.maximum(
        future_forecast.tail(config.FORECAST_HORIZON)["yhat"].values, 0
    )

    # Save model
    model_path = os.path.join(config.MODEL_DIR, f"prophet_{state}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(full_model, f)

    logger.info("[%s] Prophet metrics: %s", state, metrics)
    return {
        "model_name": "Prophet",
        "metrics": metrics,
        "val_predictions": val_pred.tolist(),
        "future_predictions": future_pred.tolist(),
        "model_path": model_path,
    }


# ═══════════════════════════════════════════════
# 3. XGBoost (with lag/rolling features)
# ═══════════════════════════════════════════════

FEATURE_COLS = None  # will be set dynamically

def _get_feature_cols(df: pd.DataFrame) -> list:
    """Get all engineered feature columns."""
    exclude = {config.DATE_COL, config.TARGET_COL, config.STATE_COL, "Category"}
    return [c for c in df.columns if c not in exclude]


def train_xgboost(train_df: pd.DataFrame, val_df: pd.DataFrame, state: str) -> dict:
    """Train XGBoost regression model using engineered features."""
    from xgboost import XGBRegressor

    logger.info("[%s] Training XGBoost...", state)

    feature_cols = _get_feature_cols(train_df)

    # Drop rows with NaN in features (from lag/rolling)
    train_clean = train_df.dropna(subset=feature_cols)
    val_clean = val_df.dropna(subset=feature_cols)

    if len(val_clean) == 0:
        logger.warning("[%s] No valid validation samples for XGBoost after dropping NaNs.", state)
        return {
            "model_name": "XGBoost",
            "metrics": {"MAE": float("inf"), "RMSE": float("inf"), "MAPE": float("inf")},
            "val_predictions": [],
            "future_predictions": [0] * config.FORECAST_HORIZON,
            "model_path": "",
        }

    X_train = train_clean[feature_cols].values
    y_train = train_clean[config.TARGET_COL].values
    X_val = val_clean[feature_cols].values
    y_val = val_clean[config.TARGET_COL].values

    model = XGBRegressor(**config.XGBOOST_PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    val_pred = np.maximum(model.predict(X_val), 0)
    metrics = evaluate(y_val, val_pred)

    # Refit on full data
    full_df = pd.concat([train_df, val_df], ignore_index=True)
    full_clean = full_df.dropna(subset=feature_cols)
    X_full = full_clean[feature_cols].values
    y_full = full_clean[config.TARGET_COL].values

    full_model = XGBRegressor(**config.XGBOOST_PARAMS)
    full_model.fit(X_full, y_full, verbose=False)

    # Recursive forecasting for future
    future_pred = _xgboost_recursive_forecast(full_df, full_model, feature_cols, state)

    # Save model
    model_path = os.path.join(config.MODEL_DIR, f"xgboost_{state}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({"model": full_model, "feature_cols": feature_cols}, f)

    logger.info("[%s] XGBoost metrics: %s", state, metrics)
    return {
        "model_name": "XGBoost",
        "metrics": metrics,
        "val_predictions": val_pred.tolist(),
        "future_predictions": future_pred,
        "model_path": model_path,
    }


def _xgboost_recursive_forecast(df: pd.DataFrame, model, feature_cols: list, state: str) -> list:
    """Recursively forecast future weeks by appending predictions and re-computing features."""
    import holidays as hol
    from src.data_loader import add_lag_and_rolling_features

    last_date = df[config.DATE_COL].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(weeks=1), periods=config.FORECAST_HORIZON, freq=config.FREQUENCY)
    predictions = []

    working_df = df.copy()
    us_holidays = hol.US(years=list(range(2019, 2028)))

    for fd in future_dates:
        new_row = {
            config.DATE_COL: fd,
            config.STATE_COL: state,
            config.TARGET_COL: np.nan,
            "Category": "Beverages",
            "day_of_week": fd.dayofweek,
            "month": fd.month,
            "week_of_year": fd.isocalendar()[1],
            "quarter": fd.quarter,
            "year": fd.year,
            "is_holiday": int(any((fd + pd.Timedelta(days=i)) in us_holidays for i in range(7))),
        }
        working_df = pd.concat([working_df, pd.DataFrame([new_row])], ignore_index=True)

        # Recompute lag & rolling features for the appended row
        target_vals = working_df[config.TARGET_COL].values
        for lag in config.LAG_FEATURES:
            col = f"lag_{lag}"
            idx = len(working_df) - 1
            if idx >= lag:
                working_df.loc[idx, col] = target_vals[idx - lag]
            else:
                working_df.loc[idx, col] = np.nan
        for w in config.ROLLING_WINDOWS:
            idx = len(working_df) - 1
            window_data = target_vals[max(0, idx - w):idx]
            if len(window_data) > 0:
                working_df.loc[idx, f"rolling_mean_{w}"] = np.nanmean(window_data)
                working_df.loc[idx, f"rolling_std_{w}"] = np.nanstd(window_data) if len(window_data) > 1 else 0
            else:
                working_df.loc[idx, f"rolling_mean_{w}"] = np.nan
                working_df.loc[idx, f"rolling_std_{w}"] = np.nan

        # Predict
        row_features = working_df.iloc[-1:][feature_cols].fillna(0).values
        pred = max(model.predict(row_features)[0], 0)
        predictions.append(pred)
        working_df.loc[working_df.index[-1], config.TARGET_COL] = pred

    return [float(p) for p in predictions]


# ═══════════════════════════════════════════════
# 4. LSTM (Deep Learning)
# ═══════════════════════════════════════════════

def train_lstm(train_df: pd.DataFrame, val_df: pd.DataFrame, state: str) -> dict:
    """Train an LSTM model for time series forecasting."""
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM as LSTMLayer, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    from sklearn.preprocessing import MinMaxScaler

    logger.info("[%s] Training LSTM...", state)
    params = config.LSTM_PARAMS

    # Use only the target column for univariate LSTM
    full_series = pd.concat([
        train_df[[config.DATE_COL, config.TARGET_COL]],
        val_df[[config.DATE_COL, config.TARGET_COL]],
    ], ignore_index=True)

    train_vals = train_df[config.TARGET_COL].values.reshape(-1, 1)
    val_vals = val_df[config.TARGET_COL].values.reshape(-1, 1)
    all_vals = full_series[config.TARGET_COL].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    scaler.fit(train_vals)
    train_scaled = scaler.transform(train_vals)
    val_scaled = scaler.transform(val_vals)
    all_scaled = scaler.transform(all_vals)

    lookback = params["lookback"]

    def create_sequences(data, lookback):
        X, y = [], []
        for i in range(lookback, len(data)):
            X.append(data[i - lookback:i, 0])
            y.append(data[i, 0])
        return np.array(X), np.array(y)

    # Training sequences
    # Combine train+val for sequence creation, then split
    combined_scaled = np.vstack([train_scaled, val_scaled])
    X_all, y_all = create_sequences(combined_scaled, lookback)

    n_train_seq = len(train_scaled) - lookback
    X_train_seq = X_all[:n_train_seq]
    y_train_seq = y_all[:n_train_seq]
    X_val_seq = X_all[n_train_seq:]
    y_val_seq = y_all[n_train_seq:]

    if len(X_train_seq) < 5 or len(X_val_seq) == 0:
        logger.warning("[%s] Not enough data for LSTM.", state)
        return {
            "model_name": "LSTM",
            "metrics": {"MAE": float("inf"), "RMSE": float("inf"), "MAPE": float("inf")},
            "val_predictions": [],
            "future_predictions": [0] * config.FORECAST_HORIZON,
            "model_path": "",
        }

    X_train_seq = X_train_seq.reshape(-1, lookback, 1)
    X_val_seq = X_val_seq.reshape(-1, lookback, 1)

    # Build LSTM model
    tf.random.set_seed(42)
    model = Sequential([
        LSTMLayer(params["units"], return_sequences=True, input_shape=(lookback, 1)),
        Dropout(params["dropout"]),
        LSTMLayer(params["units"] // 2, return_sequences=False),
        Dropout(params["dropout"]),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=params["patience"],
        restore_best_weights=True,
        verbose=0,
    )

    model.fit(
        X_train_seq, y_train_seq,
        validation_data=(X_val_seq, y_val_seq),
        epochs=params["epochs"],
        batch_size=params["batch_size"],
        callbacks=[early_stop],
        verbose=0,
    )

    # Validation predictions
    val_pred_scaled = model.predict(X_val_seq, verbose=0).flatten()
    val_pred = scaler.inverse_transform(val_pred_scaled.reshape(-1, 1)).flatten()
    val_pred = np.maximum(val_pred, 0)

    # Align val predictions with val_df (may be shorter due to lookback)
    val_actuals = val_df[config.TARGET_COL].values[-len(val_pred):]
    metrics = evaluate(val_actuals, val_pred)

    # Refit on all data and forecast future
    X_full, y_full = create_sequences(all_scaled, lookback)
    X_full = X_full.reshape(-1, lookback, 1)

    full_model = Sequential([
        LSTMLayer(params["units"], return_sequences=True, input_shape=(lookback, 1)),
        Dropout(params["dropout"]),
        LSTMLayer(params["units"] // 2, return_sequences=False),
        Dropout(params["dropout"]),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    full_model.compile(optimizer="adam", loss="mse")
    full_model.fit(X_full, y_full, epochs=params["epochs"], batch_size=params["batch_size"],
                   callbacks=[EarlyStopping(patience=params["patience"], restore_best_weights=True, verbose=0)],
                   verbose=0)

    # Recursive future forecasting
    last_seq = all_scaled[-lookback:].flatten().tolist()
    future_preds = []
    for _ in range(config.FORECAST_HORIZON):
        inp = np.array(last_seq[-lookback:]).reshape(1, lookback, 1)
        pred = full_model.predict(inp, verbose=0)[0, 0]
        future_preds.append(pred)
        last_seq.append(pred)
    future_pred = scaler.inverse_transform(np.array(future_preds).reshape(-1, 1)).flatten()
    future_pred = np.maximum(future_pred, 0)

    # Save model
    model_path = os.path.join(config.MODEL_DIR, f"lstm_{state}")
    full_model.save(model_path + ".keras")
    scaler_path = model_path + "_scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    logger.info("[%s] LSTM metrics: %s", state, metrics)
    return {
        "model_name": "LSTM",
        "metrics": metrics,
        "val_predictions": val_pred.tolist(),
        "future_predictions": future_pred.tolist(),
        "model_path": model_path,
    }
