# Complete Guide — Quickhyre Forecasting System
### Everything You Need to Know & Explain

---

## 1. What Was the Assignment?

The company **Quickhyre** gave you a dataset (Excel file) containing **weekly sales data** for **Beverages** across **43 US states** from **January 2019 to December 2023** (~5 years of data).

**They asked you to:**
1. Predict the **next 8 weeks of sales** for each state
2. Use **4 different AI/ML models** and compare them
3. Automatically pick the **best model** for each state
4. Serve the predictions through a **REST API** (like a web service other apps can call)
5. Handle messy data (missing dates, gaps, etc.)

---

## 2. What is Time Series Forecasting? (Plain English)

Imagine you have a store's sales numbers for every week for the last 5 years. **Time series forecasting** means using those past numbers to **predict future sales**.

It's like looking at a pattern:
- "Sales always go up in December" (that's **seasonality**)
- "Sales have been slowly growing year over year" (that's **trend**)
- "Last week was high, so this week will probably be similar" (that's **lag dependency**)

The computer learns these patterns and uses them to guess what happens next.

---

## 3. The Dataset — What's In It?

The Excel file `Forecasting Case- Study.xlsx` has **8,084 rows** and **4 columns**:

| Column | What it means | Example |
|--------|--------------|---------|
| **State** | Which US state | "California", "Texas", "Alabama" |
| **Date** | The week's date | "2019-01-12", "2020-03-05" |
| **Total** | Sales amount in dollars | 444,766,890.60 |
| **Category** | Product category | Always "Beverages" |

- **43 states** are covered
- **188 weeks** of data per state (about 3.5 years)
- Sales range from **$9.7 million** (small states) to **$985 million** (California)

---

## 4. What Does Our System Do? (Big Picture)

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐     ┌──────────────┐
│  Excel File  │ --> │  Clean & Prepare │ --> │  Train 4 Models │ --> │  Pick Best   │
│  (raw data)  │     │  the Data        │     │  per State      │     │  Model       │
└─────────────┘     └──────────────────┘     └─────────────────┘     └──────┬───────┘
                                                                            │
                                                                            v
                                                                     ┌──────────────┐
                                                                     │  REST API +  │
                                                                     │  Dashboard   │
                                                                     └──────────────┘
```

**Step 1:** Load the Excel data and clean it up
**Step 2:** Create smart features (patterns the models can learn from)
**Step 3:** Train 4 different forecasting models on each state
**Step 4:** Compare them and automatically pick the winner
**Step 5:** Serve predictions through a web API + visual dashboard

---

## 5. Data Preprocessing — What We Did to Clean the Data

### 5a. Handling Missing Dates
Some weeks might be missing from the data. We filled gaps using **linear interpolation** — if week 1 has sales of $100 and week 3 has $200, we estimate week 2 as $150.

### 5b. Handling Mixed Date Formats
The Excel file had dates in two formats (`2019-01-12` and `31-10-2021`). Our code auto-detects and parses both correctly.

### 5c. After Cleaning
The dataset expanded from **8,084 rows** to **11,008 rows** (because we filled in missing weeks to have a complete timeline for every state).

---

## 6. Feature Engineering — The Critical Part

**Feature engineering** means creating new columns from existing data to help the models learn better. Think of it like giving the model "cheat sheets" about patterns.

### What We Created (25 total columns):

#### Lag Features (7 features) — "What happened before?"
| Feature | Meaning |
|---------|---------|
| `lag_1` | Sales from **1 week ago** |
| `lag_2` | Sales from **2 weeks ago** |
| `lag_3` | Sales from **3 weeks ago** |
| `lag_4` | Sales from **4 weeks ago** (1 month) |
| `lag_7` | Sales from **7 weeks ago** (~2 months) |
| `lag_13` | Sales from **13 weeks ago** (~1 quarter) |
| `lag_26` | Sales from **26 weeks ago** (~6 months) |

**Why?** Because past sales are the strongest predictor of future sales. If last week was $100M, this week is probably close to $100M too.

#### Rolling Statistics (8 features) — "What's the recent average/trend?"
| Feature | Meaning |
|---------|---------|
| `rolling_mean_4` | Average sales over the **last 4 weeks** |
| `rolling_std_4` | How much sales **varied** in the last 4 weeks |
| `rolling_mean_8` | Average over **last 8 weeks** |
| `rolling_std_8` | Variation over **last 8 weeks** |
| `rolling_mean_13` | Average over **last 13 weeks** (quarter) |
| `rolling_std_13` | Variation over last quarter |
| `rolling_mean_26` | Average over **last 26 weeks** (half year) |
| `rolling_std_26` | Variation over last half year |

**Why?** Rolling averages smooth out noise. If one week had a weird spike, the average tells the model "the real trend is around here."

#### Calendar Features (6 features) — "What time is it?"
| Feature | Meaning |
|---------|---------|
| `day_of_week` | Monday=0 through Sunday=6 |
| `month` | 1 (January) through 12 (December) |
| `week_of_year` | 1 through 52 |
| `quarter` | 1 through 4 |
| `year` | 2019, 2020, 2021, etc. |
| `is_holiday` | 1 if that week contains a US holiday, 0 otherwise |

**Why?** Sales follow calendar patterns — December holidays = more beverage sales, summer = more sales, etc.

---

## 7. Train/Validation Split — No Cheating!

This is **very important**. We can't test our model using data it already saw. That would be like giving a student the exam answers before the test.

**How we split:**
- **Training data**: Everything **except** the last 8 weeks (248 weeks)
- **Validation data**: The **last 8 weeks** only (8 weeks)

We train the model on the 248 weeks, then check: "Can it correctly predict those last 8 weeks?" This tells us how good the model actually is.

> **Key Rule:** We split by TIME, not randomly. Random splitting would leak future data into training — that's called **data leakage** and it's a big no-no in time series.

---

## 8. The 4 Models — What Each One Does

### Model 1: SARIMA (Seasonal ARIMA)
**What it is:** A classical statistical model designed specifically for time series data.

**How it works (simple):** It looks at:
- How the value **changes** from week to week (Auto-Regressive)
- The **errors** the model made in past predictions (Moving Average)
- **Seasonal patterns** that repeat every year (Seasonal component)

**Configuration:** `SARIMA(1,1,1)(1,1,1,52)` — the numbers control how many past values and seasonal cycles to consider. `52` means it looks for patterns that repeat every 52 weeks (1 year).

**Pros:** Great at capturing yearly seasonality
**Cons:** Slow for long series, can't use extra features like holidays

---

### Model 2: Facebook Prophet
**What it is:** A model created by Facebook/Meta specifically for business forecasting.

**How it works (simple):** It breaks the sales data into 3 parts:
1. **Trend** — Is the overall direction going up or down?
2. **Seasonality** — Are there repeating weekly/yearly patterns?
3. **Holidays** — Does Thanksgiving/Christmas cause spikes?

Then it combines them: `Prediction = Trend + Seasonality + Holiday Effect`

**Pros:** Handles holidays automatically, very easy to use, good with missing data
**Cons:** Can be less accurate than ML models for complex patterns

---

### Model 3: XGBoost (Extreme Gradient Boosting)
**What it is:** A machine learning algorithm that builds hundreds of small decision trees and combines them.

**How it works (simple):** Imagine 300 small "experts" (decision trees). Each one is bad alone, but:
- Expert 1 makes a prediction
- Expert 2 looks at Expert 1's **mistakes** and tries to fix them
- Expert 3 fixes Expert 2's remaining mistakes
- ...and so on for 300 rounds

The final prediction is all 300 experts combined.

**This is the model that uses ALL our engineered features** (lags, rolling stats, calendar, holidays).

**Pros:** Very accurate, handles complex patterns, fast
**Cons:** Needs good feature engineering, can overfit

---

### Model 4: LSTM (Long Short-Term Memory — Deep Learning)
**What it is:** A neural network (AI/deep learning) designed for sequences.

**How it works (simple):** Think of it as a brain with **memory**:
- It reads the sales data week by week
- It has a **memory cell** that decides: "Is this week's number important to remember?"
- It can remember patterns from weeks/months ago
- After reading all the history, it predicts the next value

**Architecture we used:**
```
Input (12 past weeks) -> LSTM Layer (64 neurons) -> Dropout (prevents overfitting)
                      -> LSTM Layer (32 neurons) -> Dropout
                      -> Dense Layer (32 neurons) -> Output (1 prediction)
```

**Pros:** Can learn very complex long-term patterns automatically
**Cons:** Needs more data, slower to train, can be unpredictable

---

## 9. How We Pick the Best Model

For each state, we run all 4 models and measure 3 things:

| Metric | What it means | Simple explanation |
|--------|--------------|-------------------|
| **MAE** (Mean Absolute Error) | Average mistake size | "On average, the model was off by $X" |
| **RMSE** (Root Mean Square Error) | Average mistake size (penalizes big errors more) | Like MAE but punishes big misses harder |
| **MAPE** (Mean Absolute Percentage Error) | Average % mistake | "The model was off by X% on average" |

**Selection rule:** We pick the model with the **lowest RMSE** for each state. If two models tie, we use MAE as a tiebreaker.

**Important:** The best model can be **different for each state!** California might work best with XGBoost while Wyoming might work best with LSTM.

---

## 10. Example Results (Wyoming — Smoke Test)

| Model | MAE | RMSE | MAPE | Verdict |
|-------|-----|------|------|---------|
| SARIMA | $1,034,937 | $1,100,766 | 4.70% | Decent |
| Prophet | $1,424,406 | $1,466,986 | 6.47% | Worst |
| XGBoost | $132,770 | $144,558 | 0.60% | Good |
| **LSTM** | **$5,694** | **$6,767** | **0.03%** | **Winner!** |

The LSTM was **200x more accurate** than SARIMA for Wyoming! The system automatically selected LSTM as the best model.

---

## 11. The REST API — What It Is and Why

A **REST API** is like a web address that returns data instead of a webpage. Other apps, websites, or services can call it to get predictions.

### Our API Endpoints:

| What to call | What it does | Example |
|-------------|-------------|---------|
| `GET /api/health` | Check if the system is running | Returns "healthy" |
| `POST /api/train` | Start training all models | Kicks off the training pipeline |
| `GET /api/states` | List all 43 states | Returns ["Alabama", "Arizona", ...] |
| `GET /api/forecast/California` | Get 8-week forecast for California | Returns dates + predicted sales |
| `GET /api/forecast/all` | Get forecasts for ALL states | Returns everything |
| `GET /api/models/California` | Compare all 4 models for California | Returns metrics for each model |
| `GET /api/summary` | Get the full results summary | Shows best model per state |
| `GET /` | Open the visual Dashboard | Pretty web page with charts |

**Example API response** for `/api/forecast/California`:
```json
{
  "state": "California",
  "best_model": "LSTM",
  "forecast_horizon_weeks": 8,
  "future_dates": ["2023-12-10", "2023-12-17", ...],
  "predictions": [450000000, 455000000, ...],
  "model_metrics": {"MAE": 5000000, "RMSE": 6000000, "MAPE": 1.2}
}
```

---

## 12. Project File Structure — What Each File Does

```
Quickhyre/
│
├── app.py                          ← MAIN FILE: Run this to start everything
├── config.py                       ← All settings in one place (model parameters, paths)
├── requirements.txt                ← List of Python libraries needed
├── README.md                       ← Quick documentation
├── Forecasting Case- Study.xlsx    ← THE ORIGINAL DATASET
│
├── src/                            ← Source code folder
│   ├── __init__.py                 ← Makes this a Python package
│   ├── data_loader.py              ← Loads Excel, cleans data, creates features
│   ├── models.py                   ← All 4 model implementations
│   ├── trainer.py                  ← Runs all models for all states, picks best
│   └── api.py                      ← Flask web server + API endpoints
│
├── templates/
│   └── dashboard.html              ← The web dashboard UI
│
├── models/                         ← Saved trained models + results JSON
│   └── training_results.json       ← All results stored here after training
│
└── logs/                           ← Application log files
    └── app.log                     ← Detailed training logs
```

---

## 13. How to Run the System

### First Time (Train + Start API):
```bash
cd c:\Users\shiva\Desktop\Quickhyre
python app.py --train-api
```
This will:
1. Load and preprocess the data (~10 seconds)
2. Train all 4 models for all 43 states (~30-45 minutes)
3. Save results to `models/training_results.json`
4. Start the API server at `http://127.0.0.1:5000`

### After Training (Just Start API):
```bash
python app.py
```
This skips training and just starts the API using previously saved results.

### Open the Dashboard:
Open your browser and go to: **http://127.0.0.1:5000**

---

## 14. What to Do Now (Next Steps)

### Step 1: Wait for Training to Finish
Your terminal is currently training (you started `python app.py --train-api`). It's going through all 43 states. Each state takes about 45 seconds, so total is ~30 minutes. **Let it run — don't close the terminal.**

### Step 2: Open the Dashboard
Once training completes, the API server will start automatically. Open your browser and go to:
**http://127.0.0.1:5000**

### Step 3: Explore the Dashboard
- Select a state from the dropdown to see its forecast chart
- See which model won for that state
- Compare all 4 models' accuracy
- View the summary table showing all 43 states

### Step 4: Test the API
Open another terminal and try:
```bash
curl http://127.0.0.1:5000/api/health
curl http://127.0.0.1:5000/api/forecast/California
curl http://127.0.0.1:5000/api/summary
```

### Step 5: Record the Video
The assignment asks for a **short demo video**. Record your screen showing:
1. The terminal with training logs running
2. The dashboard with charts and model comparison
3. The API responses in a browser
4. A quick walk-through of the code structure

---

## 15. Key Points to Mention If Asked in an Interview

1. **"How did you handle missing data?"**
   → "I used linear interpolation to fill missing weeks and ensured every state has a complete weekly timeline."

2. **"Why these 4 models?"**
   → "SARIMA captures statistical seasonality, Prophet handles holidays/trends, XGBoost leverages engineered features for complex patterns, and LSTM learns long-term dependencies through deep learning."

3. **"How did you prevent data leakage?"**
   → "I used a strict time-based train/validation split — the last 8 weeks are held out for testing. No random shuffling. Features like lags are computed using only past data."

4. **"How do you select the best model?"**
   → "I compare all 4 models using RMSE on the validation set. The model with the lowest RMSE is automatically selected per state. Different states can have different winning models."

5. **"What features did you engineer?"**
   → "7 lag features (t-1 through t-26), 8 rolling statistics (mean and std over 4/8/13/26 week windows), and 6 calendar features including a US holiday flag."

6. **"Why is it a REST API?"**
   → "A REST API makes the system production-ready. Any frontend, mobile app, or service can call our API to get predictions. It decouples the ML logic from the consumer."

7. **"What if I want to retrain?"**
   → "Just call POST /api/train or run `python app.py --train`. The system retrains all models and updates the results file."

---

## 16. Technologies Used

| Technology | What it's for |
|-----------|--------------|
| **Python 3.13** | Programming language |
| **Pandas** | Data manipulation and cleaning |
| **NumPy** | Mathematical operations |
| **statsmodels** | SARIMA model implementation |
| **Facebook Prophet** | Prophet model implementation |
| **XGBoost** | Gradient boosting model |
| **TensorFlow/Keras** | LSTM deep learning model |
| **scikit-learn** | Data scaling, metrics calculation |
| **Flask** | REST API web framework |
| **Chart.js** | Dashboard charts and visualizations |
| **holidays** | US holiday detection |

---

> **Bottom line:** This system takes raw sales data, cleans it, creates smart features, trains 4 different AI models, automatically picks the best one per state, and serves 8-week predictions through a professional API with a visual dashboard. It's designed to work like a real production backend service.
