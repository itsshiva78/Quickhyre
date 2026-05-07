"""
REST API for the Forecasting System.
Endpoints:
  GET  /api/health              → Health check
  POST /api/train               → Trigger full training pipeline
  GET  /api/states              → List all states
  GET  /api/forecast/<state>    → Get forecast for a specific state
  GET  /api/forecast/all        → Get forecasts for all states
  GET  /api/models/<state>      → Get model comparison for a state
  GET  /api/summary             → Get summary of all training results
  GET  /                        → Dashboard UI
"""
import logging
import os
import sys
import json
import threading
from datetime import datetime

from flask import Flask, jsonify, request, render_template, send_from_directory
from flask_cors import CORS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "..", "templates"),
    static_folder=os.path.join(os.path.dirname(__file__), "..", "static"),
)
CORS(app)

logger = logging.getLogger(__name__)
RESULTS_PATH = os.path.join(config.MODEL_DIR, "training_results.json")

# Training state
training_status = {
    "is_training": False,
    "started_at": None,
    "completed_at": None,
    "error": None,
}


def _load_results() -> dict:
    """Load training results from disk."""
    if not os.path.exists(RESULTS_PATH):
        return {}
    with open(RESULTS_PATH, "r") as f:
        return json.load(f)


# ──────────────────────────────────────────────
# API Endpoints
# ──────────────────────────────────────────────

@app.route("/")
def dashboard():
    """Serve the dashboard UI."""
    return render_template("dashboard.html")


@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint."""
    results = _load_results()
    return jsonify({
        "status": "healthy",
        "service": "Quickhyre Forecasting API",
        "version": "1.0.0",
        "training_status": training_status,
        "models_trained": len(results) > 0,
        "states_count": len(results),
        "timestamp": datetime.now().isoformat(),
    })


@app.route("/api/train", methods=["POST"])
def trigger_training():
    """Trigger the full training pipeline (async)."""
    if training_status["is_training"]:
        return jsonify({"error": "Training already in progress", "started_at": training_status["started_at"]}), 409

    def _run_training():
        training_status["is_training"] = True
        training_status["started_at"] = datetime.now().isoformat()
        training_status["error"] = None
        try:
            from src.trainer import run_full_training
            run_full_training()
            training_status["completed_at"] = datetime.now().isoformat()
        except Exception as e:
            training_status["error"] = str(e)
            logger.error("Training failed: %s", e)
        finally:
            training_status["is_training"] = False

    thread = threading.Thread(target=_run_training, daemon=True)
    thread.start()

    return jsonify({
        "message": "Training started",
        "started_at": training_status["started_at"],
    }), 202


@app.route("/api/states", methods=["GET"])
def list_states():
    """List all states with trained models."""
    results = _load_results()
    if not results:
        return jsonify({"error": "No trained models found. Please run /api/train first."}), 404
    states = sorted(results.keys())
    return jsonify({
        "states": states,
        "count": len(states),
    })


@app.route("/api/forecast/<state>", methods=["GET"])
def get_forecast(state: str):
    """Get the 8-week forecast for a specific state (using best model)."""
    results = _load_results()
    if not results:
        return jsonify({"error": "No trained models found. Please run /api/train first."}), 404

    # Case-insensitive lookup
    state_key = None
    for s in results:
        if s.lower() == state.lower():
            state_key = s
            break
    if not state_key:
        return jsonify({"error": f"State '{state}' not found", "available_states": sorted(results.keys())}), 404

    info = results[state_key]
    return jsonify({
        "state": state_key,
        "best_model": info["best_model"],
        "forecast_horizon_weeks": config.FORECAST_HORIZON,
        "future_dates": info["future_dates"],
        "predictions": info["future_predictions"],
        "model_metrics": info["models"][info["best_model"]]["metrics"],
        "all_model_predictions": {
            name: data["future_predictions"] for name, data in info["models"].items()
        },
    })


@app.route("/api/forecast/all", methods=["GET"])
def get_all_forecasts():
    """Get forecasts for all states."""
    results = _load_results()
    if not results:
        return jsonify({"error": "No trained models found. Please run /api/train first."}), 404

    forecasts = {}
    for state, info in results.items():
        forecasts[state] = {
            "best_model": info["best_model"],
            "future_dates": info["future_dates"],
            "predictions": info["future_predictions"],
            "metrics": info["models"][info["best_model"]]["metrics"],
        }
    return jsonify({
        "total_states": len(forecasts),
        "forecast_horizon_weeks": config.FORECAST_HORIZON,
        "forecasts": forecasts,
    })


@app.route("/api/models/<state>", methods=["GET"])
def get_model_comparison(state: str):
    """Get detailed model comparison for a specific state."""
    results = _load_results()
    if not results:
        return jsonify({"error": "No trained models found. Please run /api/train first."}), 404

    state_key = None
    for s in results:
        if s.lower() == state.lower():
            state_key = s
            break
    if not state_key:
        return jsonify({"error": f"State '{state}' not found"}), 404

    info = results[state_key]
    comparison = []
    for name, data in info["models"].items():
        comparison.append({
            "model": name,
            "metrics": data["metrics"],
            "training_time_sec": data.get("training_time_sec", 0),
            "is_best": name == info["best_model"],
            "future_predictions": data["future_predictions"],
        })
    # Sort by RMSE
    comparison.sort(key=lambda x: x["metrics"]["RMSE"])

    return jsonify({
        "state": state_key,
        "best_model": info["best_model"],
        "models": comparison,
        "future_dates": info["future_dates"],
    })


@app.route("/api/summary", methods=["GET"])
def get_summary():
    """Get a summary of all training results."""
    results = _load_results()
    if not results:
        return jsonify({"error": "No trained models found. Please run /api/train first."}), 404

    # Count best model selections
    best_model_counts = {}
    state_summaries = []
    for state, info in sorted(results.items()):
        best = info["best_model"]
        best_model_counts[best] = best_model_counts.get(best, 0) + 1
        state_summaries.append({
            "state": state,
            "best_model": best,
            "best_rmse": info["models"][best]["metrics"]["RMSE"],
            "best_mae": info["models"][best]["metrics"]["MAE"],
            "best_mape": info["models"][best]["metrics"]["MAPE"],
        })

    return jsonify({
        "total_states": len(results),
        "best_model_distribution": best_model_counts,
        "states": state_summaries,
        "training_status": training_status,
    })


@app.route("/api/training-status", methods=["GET"])
def get_training_status():
    """Check training status."""
    return jsonify(training_status)


# ──────────────────────────────────────────────
# Error Handlers
# ──────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found", "available_endpoints": [
        "GET  /api/health",
        "POST /api/train",
        "GET  /api/states",
        "GET  /api/forecast/<state>",
        "GET  /api/forecast/all",
        "GET  /api/models/<state>",
        "GET  /api/summary",
        "GET  /api/training-status",
    ]}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error", "details": str(e)}), 500


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(config.LOG_DIR, "api.log")),
        ],
    )
    logger.info("Starting Quickhyre Forecasting API on %s:%d", config.API_HOST, config.API_PORT)
    app.run(host=config.API_HOST, port=config.API_PORT, debug=config.API_DEBUG)
