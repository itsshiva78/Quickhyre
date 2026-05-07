# 4-Minute Video Script — Quickhyre Forecasting Demo

---

## SCENE 1 — Intro (20 seconds)

**Show:** VS Code with the project folder open

**Say:**
> "Hi, I'm Shiva. This is my end-to-end time series forecasting system for the Quickhyre assignment. It takes weekly beverage sales data from 43 US states, trains 4 models — SARIMA, Prophet, XGBoost, and LSTM — automatically picks the best one for each state, and serves 8-week predictions through a REST API with a dashboard. Let me walk you through it."

---

## SCENE 2 — Code Walkthrough (1 min 20 sec)

### Part A — Data & Features (40 sec)

**Show:** Open `src/data_loader.py`, scroll slowly

**Say:**
> "Starting with data preprocessing. The raw Excel file has 8,000 rows. We parse mixed date formats, then fill any missing weeks using linear interpolation — this gives us a clean complete timeline of about 11,000 rows."

*(Scroll to `add_time_features` around line 64)*

> "For feature engineering — this is the critical part — I created 25 features total. Calendar features like month, week of year, and a US holiday flag. Lag features — past sales from 1 week ago, 7 weeks, up to 26 weeks back. And rolling statistics — the mean and standard deviation over 4, 8, 13, and 26-week windows."

*(Scroll to `train_val_split` around line 128)*

> "For the train-val split, I use the last 8 weeks as validation — strictly time-based, no random shuffling, so there's zero data leakage."

### Part B — Models (40 sec)

**Show:** Open `src/models.py`, scroll through each section

*(Scroll to SARIMA, line ~41)*
> "Four models are implemented. First, **SARIMA** — a classical statistical model with yearly seasonal order of 52 weeks."

*(Scroll to Prophet, line ~113)*
> "**Facebook Prophet** — decomposes the series into trend, seasonality, and US holiday effects."

*(Scroll to XGBoost, line ~188)*
> "**XGBoost** — gradient boosting with 300 trees, using all the engineered lag and rolling features. It does recursive forecasting for future weeks."

*(Scroll to LSTM, line ~311)*
> "And **LSTM** — a deep learning model with two LSTM layers, dropout, and early stopping. It uses a 12-week lookback window."

*(Open `src/trainer.py`, scroll to `select_best_model` line ~58)*
> "The trainer runs all 4 models per state and selects the winner based on lowest RMSE."

---

## SCENE 3 — Training Logs (30 seconds)

**Show:** Switch to the terminal where training ran

**Say:**
> "Here are the training logs. You can see for each state, all 4 models are trained and their metrics are printed. For example, Alabama — SARIMA got an RMSE of 14 million, Prophet 12 million, XGBoost 4.7 million, and LSTM won with just 666 thousand. The system automatically selected LSTM as the best model for that state. Each state can have a different winner."

---

## SCENE 4 — Dashboard Demo (1 min 20 sec)

**Show:** Switch to browser at `http://127.0.0.1:5000`

**Say:**
> "Here's the live dashboard."

*(Point to stats at top)*
> "43 states modeled, 172 models trained — 4 per state. Forecast horizon is 8 weeks."

*(Select "California" from dropdown)*
> "Selecting California — the forecast chart shows all 4 models' predictions with the best model highlighted. The bar chart on the right compares MAE, RMSE, and MAPE across models."

*(Scroll to metrics table)*
> "The metrics table shows exact accuracy numbers and training time for each model."

*(Select a different state like "Texas")*
> "Switching to Texas — notice the best model might be different here because each state has unique patterns."

*(Scroll to summary table at bottom)*
> "And at the bottom, the full summary table shows all 43 states with their winning models and accuracy."

---

## SCENE 5 — API + Closing (30 seconds)

**Show:** New browser tab

*(Type `http://127.0.0.1:5000/api/forecast/California` in URL bar)*
> "The system also has a REST API. Here's the forecast endpoint — it returns the state, best model, prediction dates, and sales values as JSON. Any application can consume this."

*(Pause)*
> "To summarize — data preprocessing, feature engineering, 4 models with automatic selection, REST API, and a visual dashboard. Thank you for watching."

---

## Timing Check

| Scene | Duration |
|-------|----------|
| 1. Intro | 0:20 |
| 2. Code walkthrough | 1:20 |
| 3. Training logs | 0:30 |
| 4. Dashboard | 1:20 |
| 5. API + Closing | 0:30 |
| **Total** | **4:00** |
