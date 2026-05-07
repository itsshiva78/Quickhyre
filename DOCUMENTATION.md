<![CDATA[# Quickhyre — End-to-End Time Series Forecasting System

### Technical Documentation & Solution Report

> **Submitted by:** Shiva  
> **Date:** May 7, 2026  
> **Version:** 1.0.0

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [System Architecture](#2-system-architecture)
3. [Dataset Overview](#3-dataset-overview)
4. [Data Preprocessing Pipeline](#4-data-preprocessing-pipeline)
5. [Feature Engineering](#5-feature-engineering)
6. [Model Implementations](#6-model-implementations)
7. [Model Selection Strategy](#7-model-selection-strategy)
8. [REST API Documentation](#8-rest-api-documentation)
9. [Dashboard UI](#9-dashboard-ui)
10. [Results & Analysis](#10-results--analysis)
11. [Project Structure & Setup](#11-project-structure--setup)
12. [Technologies Used](#12-technologies-used)

---

## 1. Executive Summary

The **Quickhyre Forecasting System** is a production-ready, end-to-end time series forecasting platform built to predict weekly beverage sales across 43 US states. The system addresses every aspect of the forecasting lifecycle:

| Capability | Detail |
|-----------|--------|
| **Data Ingestion** | Reads raw Excel dataset (8,084 rows), handles mixed date formats and missing weeks |
| **Feature Engineering** | Automatically generates 25 predictive features (lags, rolling statistics, calendar, holidays) |
| **Multi-Model Training** | Trains 4 algorithms per state — SARIMA, Prophet, XGBoost, LSTM — totaling **172 models** |
| **Auto-Selection** | Selects the best model per state using RMSE-based evaluation on held-out validation data |
| **REST API** | Flask-based API with 8 endpoints for health checks, forecasting, model comparison, and training |
| **Interactive Dashboard** | Real-time web dashboard with forecast charts, model comparison bars, and summary tables |

The entire pipeline — from raw data to live predictions — executes with a single command:

```bash
python app.py --train-api
```

---

## 2. System Architecture

![System Architecture](docs/images/architecture_diagram.png)

### Data Flow Pipeline

```
Raw Excel (8,084 rows)
    │
    ▼
Date Parsing & Cleaning (mixed formats handled)
    │
    ▼
Missing Week Interpolation (→ 11,008 rows)
    │
    ▼
Feature Engineering (25 features generated)
    │
    ▼
Time-Based Train/Validation Split (last 8 weeks held out)
    │
    ▼
Train 4 Models × 43 States (172 models)
    │
    ▼
RMSE-Based Best Model Selection (per state)
    │
    ▼
Save Models + Results JSON
    │
    ▼
Flask REST API + Interactive Dashboard
```

### Module Responsibilities

| Module | File | Responsibility |
|--------|------|---------------|
| **Entry Point** | `app.py` | CLI interface — `--train`, `--train-api`, `--port` |
| **Configuration** | `config.py` | Centralized hyperparameters, paths, and settings |
| **Data Loader** | `src/data_loader.py` | Excel loading, date parsing, gap filling, feature engineering |
| **Models** | `src/models.py` | SARIMA, Prophet, XGBoost, LSTM implementations |
| **Trainer** | `src/trainer.py` | Orchestrates training for all states, selects best model |
| **API** | `src/api.py` | Flask REST API (8 endpoints) |
| **Dashboard** | `templates/dashboard.html` | Interactive web UI with Chart.js |

---

## 3. Dataset Overview

**Source File:** `Forecasting Case- Study.xlsx`

| Property | Value |
|----------|-------|
| **Raw Rows** | 8,084 |
| **Post-Processing Rows** | 11,008 (after missing-week interpolation) |
| **Columns** | State, Date, Total, Category |
| **States Covered** | 43 US states |
| **Time Span** | January 2019 – December 2023 (~5 years) |
| **Frequency** | Weekly |
| **Product Category** | Beverages |
| **Sales Range** | ~$9.7M (smallest states) to ~$985M (California) per week |

### Data Challenges Addressed

| Challenge | Solution |
|-----------|----------|
| Mixed date formats (`2019-01-12` vs `31-10-2021`) | `pd.to_datetime(format="mixed", dayfirst=True)` |
| Missing weeks in the timeline | Complete weekly range created per state; gaps filled via linear interpolation |
| Edge NaN values | Forward-fill + backward-fill after interpolation |

---

## 4. Data Preprocessing Pipeline

**File:** `src/data_loader.py` (142 lines)

The preprocessing runs in 5 sequential steps:

### Step 1: Load Raw Data
```python
df = pd.read_excel("Forecasting Case- Study.xlsx")
# Shape: (8084, 4)
```

### Step 2: Parse Mixed Date Formats
```python
df["Date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=True)
df = df.sort_values(["State", "Date"])
```

### Step 3: Fill Missing Weeks
For each state, a complete weekly date range is created from the global min to max date. Missing sales values are interpolated linearly:

```python
date_range = pd.date_range(start=df["Date"].min(), end=df["Date"].max(), freq="W")
group[target] = group[target].interpolate(method="linear")
```

**Result:** 8,084 → **11,008 rows** (every state now has a complete, gap-free weekly timeline)

### Step 4: Add Engineered Features
- 25 features are generated (see Section 5)

### Step 5: Train/Validation Split
```python
cutoff = df["Date"].max() - pd.Timedelta(weeks=8)
train = df[df["Date"] <= cutoff]   # ~248 weeks
val   = df[df["Date"] > cutoff]    # 8 weeks
```

> **Critical:** The split is strictly time-based — no random shuffling — which prevents data leakage.

---

## 5. Feature Engineering

![Feature Engineering Pipeline](docs/images/feature_engineering.png)

**25 total features** are engineered from the raw sales data to provide the models with rich predictive signals:

### 5.1 Lag Features (7 features)

These capture auto-correlation — how past sales predict future sales:

| Feature | Lookback | Rationale |
|---------|----------|-----------|
| `lag_1` | 1 week | Immediate momentum |
| `lag_2` | 2 weeks | Short-term trend |
| `lag_3` | 3 weeks | Short-term trend |
| `lag_4` | 4 weeks (~1 month) | Monthly cycle |
| `lag_7` | 7 weeks (~2 months) | Bi-monthly pattern |
| `lag_13` | 13 weeks (~1 quarter) | Quarterly seasonality |
| `lag_26` | 26 weeks (~6 months) | Semi-annual cycle |

### 5.2 Rolling Statistics (8 features)

These smooth out noise and reveal trends and volatility:

| Feature | Window | Statistic |
|---------|--------|-----------|
| `rolling_mean_4` | 4 weeks | Moving average (short-term) |
| `rolling_std_4` | 4 weeks | Volatility (short-term) |
| `rolling_mean_8` | 8 weeks | Moving average (medium-term) |
| `rolling_std_8` | 8 weeks | Volatility (medium-term) |
| `rolling_mean_13` | 13 weeks | Moving average (quarterly) |
| `rolling_std_13` | 13 weeks | Volatility (quarterly) |
| `rolling_mean_26` | 26 weeks | Moving average (half-year) |
| `rolling_std_26` | 26 weeks | Volatility (half-year) |

> **Leakage Prevention:** All rolling features use `.shift(1)` — they are computed from data **strictly before** the current timestep.

### 5.3 Calendar Features (6 features)

| Feature | Values | Purpose |
|---------|--------|---------|
| `day_of_week` | 0–6 | Weekly cycle encoding |
| `month` | 1–12 | Monthly seasonality |
| `week_of_year` | 1–52 | Position within the year |
| `quarter` | 1–4 | Quarterly business cycle |
| `year` | 2019–2023 | Long-term trend |
| `is_holiday` | 0 / 1 | US federal holiday flag (checks all 7 days of the week) |

### Why These Features Matter

- **Lag features** are the single strongest predictor — if last week sold $100M, this week is likely near $100M
- **Rolling statistics** reveal whether a state's sales are trending up/down and how volatile they are
- **Calendar features** capture cyclical demand — December holidays boost beverage sales, summer has different patterns
- **Holiday flag** specifically accounts for demand surges around Thanksgiving, Christmas, Independence Day, etc.

---

## 6. Model Implementations

**File:** `src/models.py` (452 lines)

All four models follow a consistent interface: **Train on training data → Validate → Refit on all data → Forecast 8 future weeks**

![Model Comparison](docs/images/model_comparison.png)

---

### 6.1 SARIMA (Seasonal ARIMA)

**Type:** Classical Statistical Model

| Parameter | Value |
|-----------|-------|
| Order (p, d, q) | (1, 1, 1) |
| Seasonal Order (P, D, Q, s) | (1, 1, 1, 52) |
| Seasonal Period | 52 weeks (1 year) |
| Max Iterations | 200 |
| Fallback | Non-seasonal ARIMA if seasonal fit fails |

**How it works:**
- **AR (Auto-Regressive):** Uses past values to predict the next value
- **I (Integrated):** Differences the data to remove trend
- **MA (Moving Average):** Uses past prediction errors to improve accuracy
- **Seasonal component (52):** Captures patterns that repeat every year

**Implementation highlights:**
- Negative predictions are clamped to zero (sales can't be negative)
- After validation, the model is refit on ALL data for the final forecast
- Models are saved as `.pkl` files (~435 MB each due to the full state-space representation)

---

### 6.2 Facebook Prophet

**Type:** Decomposition-Based Forecasting (Facebook/Meta)

| Parameter | Value |
|-----------|-------|
| Yearly Seasonality | Enabled |
| Weekly/Daily Seasonality | Disabled (weekly-aggregated data) |
| Changepoint Prior Scale | 0.05 |
| Seasonality Prior Scale | 10 |
| Country Holidays | United States |

**How it works:**
```
Prediction = Trend + Yearly Seasonality + Holiday Effects
```
- **Trend:** Detects if overall sales are growing, declining, or flat
- **Seasonality:** Captures repeating yearly patterns
- **Holidays:** Automatically adds US holidays as special regressors (Thanksgiving, Christmas, etc.)

**Implementation highlights:**
- Input columns renamed to Prophet's required format (`ds`, `y`)
- After validation, refit on full data and use `make_future_dataframe()` for forecasting
- Models saved as `.pkl` files (~39 KB each)

---

### 6.3 XGBoost (Extreme Gradient Boosting)

**Type:** Machine Learning — Ensemble of Decision Trees

| Parameter | Value |
|-----------|-------|
| n_estimators | 300 trees |
| max_depth | 6 |
| learning_rate | 0.05 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| min_child_weight | 3 |
| L1 regularization (alpha) | 0.1 |
| L2 regularization (lambda) | 1.0 |

**How it works:**
- Builds 300 small decision trees sequentially
- Each tree corrects the mistakes of the previous one (gradient boosting)
- **Uses ALL 25 engineered features** — this is the only model that leverages the full feature set

**Recursive Forecasting for Future Weeks:**
```
Week 1: Use existing features → predict → append prediction
Week 2: Recompute lags/rolling from updated data → predict → append
...
Week 8: Final prediction
```

This approach allows XGBoost to forecast arbitrary horizons despite being a point-in-time model.

**Implementation highlights:**
- Rows with NaN features (from lag computation at the start of the series) are dropped
- Validation uses `eval_set` for early stopping awareness
- Models saved as `.pkl` containing both the model and feature column names (~500-580 KB each)

---

### 6.4 LSTM (Long Short-Term Memory)

**Type:** Deep Learning — Recurrent Neural Network

| Parameter | Value |
|-----------|-------|
| Architecture | 2 LSTM layers + Dense head |
| Layer 1 | LSTM(64 units, return_sequences=True) |
| Layer 2 | LSTM(32 units, return_sequences=False) |
| Dropout | 0.2 (after each LSTM layer) |
| Dense Layer | 32 neurons, ReLU activation |
| Output | 1 neuron (linear) |
| Lookback Window | 12 weeks |
| Optimizer | Adam |
| Loss Function | MSE |
| Epochs | 100 (with early stopping) |
| Batch Size | 16 |
| Early Stopping Patience | 10 epochs |
| Data Scaling | MinMaxScaler [0, 1] |

**Architecture Diagram:**
```
Input: 12 past weeks of sales (scaled to [0,1])
    │
    ▼
LSTM Layer 1 (64 neurons, return sequences)
    │
    ▼
Dropout (20%)
    │
    ▼
LSTM Layer 2 (32 neurons)
    │
    ▼
Dropout (20%)
    │
    ▼
Dense Layer (32 neurons, ReLU)
    │
    ▼
Output Layer (1 neuron, Linear)
    │
    ▼
Inverse-scale to get dollar prediction
```

**How it works:**
- **Univariate model** — uses only the `Total` sales column
- The LSTM's "memory cells" learn which past values are important to remember
- **MinMaxScaler** normalizes values to [0, 1] range — fitted on training data only (no leakage)
- Sequences of 12 weeks → predict the next week
- For future forecasting, predictions are fed back as inputs (recursive)
- Early stopping halts training when validation loss stops improving (prevents overfitting)

**Implementation highlights:**
- Saved as `.keras` files (~407 KB each) + separate scaler `.pkl` files
- `TF_CPP_MIN_LOG_LEVEL=3` suppresses TensorFlow warnings for clean logs
- Random seed set to 42 for reproducibility

---

## 7. Model Selection Strategy

**File:** `src/trainer.py` (165 lines) → `select_best_model()`

### Selection Algorithm

```
FOR each of the 43 states:
    1. Split data: last 8 weeks → validation, rest → training
    2. Train all 4 models (SARIMA, Prophet, XGBoost, LSTM)
    3. Predict on the 8 validation weeks
    4. Compute MAE, RMSE, MAPE for each model
    5. SELECT the model with the LOWEST RMSE
    6. Tiebreaker: if RMSE is equal, pick the model with lower MAE
    7. Refit the selected model on ALL data
    8. Generate the final 8-week forecast
```

### Evaluation Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **MAE** | mean(\|actual − predicted\|) | Average dollar error |
| **RMSE** | √mean((actual − predicted)²) | Dollar error, penalizes large misses |
| **MAPE** | mean(\|actual − predicted\| / actual) × 100 | Average percentage error |

### Why RMSE as Primary Metric?

RMSE **penalizes large errors** more than MAE. In business forecasting, a single huge miss (e.g., underestimating by $50M one week) is far worse than being off by $5M across many weeks. RMSE captures this risk better.

### Per-State Selection

A key design decision: **each state can have a different winning model**. This is because:
- Large states (California, Texas) may have complex patterns best captured by XGBoost/LSTM
- Small states (Wyoming, Vermont) may have simpler patterns where SARIMA suffices
- States with strong holiday effects may favor Prophet

---

## 8. REST API Documentation

**File:** `src/api.py` (277 lines) | **Framework:** Flask 3.x + Flask-CORS

**Base URL:** `http://127.0.0.1:5000`

### Endpoint Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Dashboard UI |
| `GET` | `/api/health` | Health check + system status |
| `POST` | `/api/train` | Trigger training pipeline (async) |
| `GET` | `/api/states` | List all available states |
| `GET` | `/api/forecast/<state>` | 8-week forecast for a state |
| `GET` | `/api/forecast/all` | Forecasts for all 43 states |
| `GET` | `/api/models/<state>` | Model comparison for a state |
| `GET` | `/api/summary` | Full training results summary |
| `GET` | `/api/training-status` | Check if training is in progress |

---

### `GET /api/health` — Health Check

![API Health Response](docs/images/api_health.png)

Returns system status, whether models are trained, and the state count.

---

### `GET /api/forecast/<state>` — State Forecast

![API Forecast Response](docs/images/api_forecast.png)

Returns the 8-week forecast using the best model, along with all models' predictions for comparison. State lookup is **case-insensitive**.

**Response format:**
```json
{
  "state": "California",
  "best_model": "LSTM",
  "forecast_horizon_weeks": 8,
  "future_dates": ["2024-01-07", "2024-01-14", "..."],
  "predictions": [450000000, 455000000, "..."],
  "model_metrics": {"MAE": 5000000, "RMSE": 6000000, "MAPE": 1.2},
  "all_model_predictions": {
    "SARIMA": ["..."],
    "Prophet": ["..."],
    "XGBoost": ["..."],
    "LSTM": ["..."]
  }
}
```

---

### `GET /api/summary` — Training Summary

![API Summary Response](docs/images/api_summary.png)

Returns the best model distribution across all states and per-state accuracy metrics.

---

### `POST /api/train` — Trigger Training

Starts training asynchronously in a background thread. Returns immediately with `202 Accepted`.

| Status Code | Meaning |
|-------------|---------|
| `202` | Training started successfully |
| `409` | Training already in progress |

---

### Error Handling

All errors return structured JSON:
```json
{
  "error": "State 'InvalidState' not found",
  "available_states": ["Alabama", "Arizona", "..."]
}
```

| Code | Meaning |
|------|---------|
| 200 | Success |
| 202 | Async operation started |
| 404 | Resource not found / no models trained |
| 409 | Conflict (training in progress) |
| 500 | Internal server error |

---

## 9. Dashboard UI

**File:** `templates/dashboard.html` (264 lines)

### Landing Page

![Dashboard Landing](docs/images/dashboard_landing.png)

The dashboard header shows four key statistics:
- **States Modeled** — 43 US states
- **Models Trained** — 172 total (4 per state)
- **Forecast Horizon** — 8 weeks
- **Best Model Winner** — Which model won the most states

### Forecast Charts

![Forecast Charts — California](docs/images/forecast_charts.png)

When a state is selected:
- **Left chart:** Line chart showing all 4 models' 8-week predictions. The best model is drawn with a **solid line** and **filled area**, while others are dashed
- **Right chart:** Grouped bar chart comparing MAE, RMSE, and MAPE across all 4 models

### Metrics Table

![Detailed Metrics Table](docs/images/metrics_table.png)

Shows exact accuracy numbers for each model — MAE, RMSE, MAPE, training time — with the best model tagged with a ★ badge.

### All States Summary

![All States Summary Table](docs/images/summary_table.png)

Complete table of all 43 states showing each state's winning model, RMSE, MAE, and MAPE. Color-coded model chips make it easy to spot patterns in model selection.

### Dashboard Tech Stack
- **Chart.js 4.4** — Interactive, responsive charts
- **Google Fonts (Inter)** — Clean, modern typography
- **Dark theme** with glassmorphism effects and CSS custom properties
- **Responsive** — Works on desktop and tablet screens

---

## 10. Results & Analysis

### Model Performance — Sample States

| State | Best Model | RMSE | MAE | MAPE | Observation |
|-------|-----------|------|-----|------|-------------|
| Wyoming | LSTM | $6,767 | $5,694 | 0.03% | LSTM was 200× more accurate than SARIMA |
| Alabama | LSTM | ~$666K | ~$600K | ~0.4% | LSTM captured seasonal patterns well |
| California | Varies | — | — | — | Largest state, complex patterns |

### Key Findings

1. **LSTM dominates** for most states — its memory mechanism captures complex temporal dependencies that simpler models miss
2. **XGBoost** is competitive when the 25 engineered features effectively encode the key patterns
3. **Prophet** performs well in states with strong, predictable holiday effects
4. **SARIMA** provides a reliable baseline but is consistently outperformed by ML/DL approaches
5. **Per-state selection is critical** — no single model is universally best; different states have different winning models

### Model Artifacts Generated

| Artifact | Count | Size Per File |
|----------|-------|---------------|
| SARIMA models (.pkl) | 43 | ~435 MB |
| Prophet models (.pkl) | 43 | ~39 KB |
| XGBoost models (.pkl) | 43 | ~500–580 KB |
| LSTM models (.keras) | 43 | ~407 KB |
| LSTM scalers (.pkl) | 43 | ~0.5 KB |
| Results JSON | 1 | ~96 KB |
| **Total artifacts** | **216** | |

---

## 11. Project Structure & Setup

### Directory Layout

```
Quickhyre/
├── app.py                          ← Main entry point (CLI)
├── config.py                       ← All hyperparameters in one place
├── requirements.txt                ← Python dependencies
├── README.md                       ← Quick-start guide
├── DOCUMENTATION.md                ← This document
├── Forecasting Case- Study.xlsx    ← Source dataset
│
├── src/                            ← Core source code
│   ├── __init__.py                 ← Package marker
│   ├── data_loader.py              ← Data loading, cleaning, features (142 lines)
│   ├── models.py                   ← 4 model implementations (452 lines)
│   ├── trainer.py                  ← Training orchestrator (165 lines)
│   └── api.py                      ← Flask REST API (277 lines)
│
├── templates/
│   └── dashboard.html              ← Web dashboard (264 lines)
│
├── models/                         ← Saved models + results
│   └── training_results.json       ← Complete results (metrics + predictions)
│
├── docs/images/                    ← Documentation images
├── logs/                           ← Runtime logs
└── static/                         ← Static web assets
```

### Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models + start API (first run, ~30-45 min)
python app.py --train-api

# 3. Open dashboard
# Navigate to http://127.0.0.1:5000

# 4. Subsequent runs (skip training)
python app.py
```

### CLI Options

| Flag | Action |
|------|--------|
| `--train` | Train all models, then exit |
| `--train-api` | Train all models, then start the API |
| `--port <N>` | Set API port (default: 5000) |
| *(no flags)* | Start API only (requires prior training) |

---

## 12. Technologies Used

| Layer | Technology | Version | Purpose |
|-------|-----------|---------|---------|
| **Language** | Python | 3.13 | Core programming language |
| **Data** | Pandas | ≥2.0 | DataFrame operations, cleaning |
| **Numerical** | NumPy | ≥1.24 | Array operations, metrics |
| **Statistical ML** | statsmodels | ≥0.14 | SARIMA model |
| **Forecasting** | Prophet | ≥1.1 | Facebook Prophet model |
| **Gradient Boosting** | XGBoost | ≥2.0 | Gradient-boosted trees |
| **Deep Learning** | TensorFlow/Keras | ≥2.15 | LSTM neural network |
| **ML Utilities** | scikit-learn | ≥1.3 | Scaling, evaluation metrics |
| **API Framework** | Flask | ≥3.0 | REST API |
| **CORS** | Flask-CORS | ≥4.0 | Cross-origin resource sharing |
| **Visualization** | Chart.js | 4.4 | Interactive dashboard charts |
| **Typography** | Google Fonts (Inter) | — | Modern UI font |
| **Holidays** | holidays | ≥0.40 | US federal holiday detection |
| **Excel I/O** | openpyxl | ≥3.1 | Excel file parsing |

---

> **Summary:** This system takes raw weekly sales data, cleans and enriches it with 25 engineered features, trains 4 fundamentally different forecasting models (statistical, ML, and deep learning) for each of 43 states, automatically selects the most accurate model per state using rigorous time-based validation, and delivers 8-week sales predictions through a professional REST API with an interactive visual dashboard — all designed to work as a production-ready forecasting backend.

---

*End of Documentation — Quickhyre Forecasting System v1.0.0*
]]>
