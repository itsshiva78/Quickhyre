"""
Quickhyre Forecasting System — Main Entry Point.
Usage:
  python app.py              → Start API server (default)
  python app.py --train      → Run training pipeline only
  python app.py --train-api  → Run training then start API
"""
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import config

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(config.LOG_DIR, "app.log")),
        ],
    )

def main():
    parser = argparse.ArgumentParser(description="Quickhyre Forecasting System")
    parser.add_argument("--train", action="store_true", help="Run training pipeline")
    parser.add_argument("--train-api", action="store_true", help="Train then start API")
    parser.add_argument("--port", type=int, default=config.API_PORT, help="API port")
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger("app")

    if args.train or args.train_api:
        logger.info("Starting training pipeline...")
        from src.trainer import run_full_training
        run_full_training()
        logger.info("Training complete!")
        if not args.train_api:
            return

    logger.info("Starting Forecasting API server...")
    from src.api import app
    app.run(host=config.API_HOST, port=args.port, debug=config.API_DEBUG)

if __name__ == "__main__":
    main()
