"""
Training Orchestrator.
Runs all models for all states, compares results, and selects the best model per state.
"""
import logging
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from src.data_loader import prepare_data, get_state_series, train_val_split
from src.models import train_sarima, train_prophet, train_xgboost, train_lstm

logger = logging.getLogger(__name__)

RESULTS_PATH = os.path.join(config.MODEL_DIR, "training_results.json")


def train_all_models_for_state(state_df: pd.DataFrame, state: str) -> dict:
    """Train all 4 models for a single state and return results."""
    train_df, val_df = train_val_split(state_df)

    results = {}
    model_trainers = {
        "SARIMA": train_sarima,
        "Prophet": train_prophet,
        "XGBoost": train_xgboost,
        "LSTM": train_lstm,
    }

    for name, trainer in model_trainers.items():
        try:
            t0 = time.time()
            result = trainer(train_df, val_df, state)
            result["training_time_sec"] = round(time.time() - t0, 2)
            results[name] = result
            logger.info("[%s] %s completed in %.1fs", state, name, result["training_time_sec"])
        except Exception as e:
            logger.error("[%s] %s FAILED: %s", state, name, str(e))
            results[name] = {
                "model_name": name,
                "metrics": {"MAE": float("inf"), "RMSE": float("inf"), "MAPE": float("inf")},
                "val_predictions": [],
                "future_predictions": [0] * config.FORECAST_HORIZON,
                "model_path": "",
                "error": str(e),
                "training_time_sec": 0,
            }

    return results


def select_best_model(results: dict) -> str:
    """Select the best model based on RMSE (primary) with MAE as tiebreaker."""
    best_name = None
    best_rmse = float("inf")
    best_mae = float("inf")

    for name, res in results.items():
        rmse = res["metrics"]["RMSE"]
        mae = res["metrics"]["MAE"]
        if rmse < best_rmse or (rmse == best_rmse and mae < best_mae):
            best_rmse = rmse
            best_mae = mae
            best_name = name

    logger.info("Best model: %s (RMSE=%.2f, MAE=%.2f)", best_name, best_rmse, best_mae)
    return best_name


def run_full_training(data_path: str = None) -> dict:
    """
    Master orchestrator: preprocess → train all models for all states → select best.
    Returns a dict keyed by state with all model results and best model selection.
    """
    logger.info("=" * 60)
    logger.info("Starting Full Training Pipeline")
    logger.info("=" * 60)

    df = prepare_data(data_path)
    states = sorted(df[config.STATE_COL].unique())
    logger.info("Training models for %d states", len(states))

    all_results = {}
    last_date = df[config.DATE_COL].max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(weeks=1),
        periods=config.FORECAST_HORIZON,
        freq=config.FREQUENCY,
    )

    for i, state in enumerate(states, 1):
        logger.info("-" * 40)
        logger.info("[%d/%d] Processing state: %s", i, len(states), state)
        logger.info("-" * 40)

        state_df = get_state_series(df, state)
        results = train_all_models_for_state(state_df, state)
        best_model = select_best_model(results)

        all_results[state] = {
            "models": {},
            "best_model": best_model,
            "future_dates": [d.strftime("%Y-%m-%d") for d in future_dates],
            "future_predictions": results[best_model]["future_predictions"],
        }

        # Store per-model summaries (drop large arrays for JSON storage)
        for name, res in results.items():
            all_results[state]["models"][name] = {
                "metrics": res["metrics"],
                "training_time_sec": res.get("training_time_sec", 0),
                "future_predictions": res["future_predictions"],
            }

    # Save results
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info("Training results saved to %s", RESULTS_PATH)

    # Print summary table
    _print_summary(all_results)

    return all_results


def _print_summary(all_results: dict):
    """Print a formatted summary table of all results."""
    print("\n" + "=" * 100)
    print("TRAINING RESULTS SUMMARY")
    print("=" * 100)
    print(f"{'State':<20} {'Best Model':<12} {'SARIMA RMSE':>14} {'Prophet RMSE':>14} {'XGBoost RMSE':>14} {'LSTM RMSE':>14}")
    print("-" * 100)

    for state in sorted(all_results.keys()):
        info = all_results[state]
        sarima_rmse = info["models"].get("SARIMA", {}).get("metrics", {}).get("RMSE", "N/A")
        prophet_rmse = info["models"].get("Prophet", {}).get("metrics", {}).get("RMSE", "N/A")
        xgb_rmse = info["models"].get("XGBoost", {}).get("metrics", {}).get("RMSE", "N/A")
        lstm_rmse = info["models"].get("LSTM", {}).get("metrics", {}).get("RMSE", "N/A")
        print(
            f"{state:<20} {info['best_model']:<12} "
            f"{str(sarima_rmse):>14} {str(prophet_rmse):>14} "
            f"{str(xgb_rmse):>14} {str(lstm_rmse):>14}"
        )

    print("=" * 100)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(config.LOG_DIR, "training.log")),
        ],
    )
    run_full_training()
