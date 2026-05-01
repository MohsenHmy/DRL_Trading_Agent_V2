"""
run_live.py — Live trading entry point (MT5 edition)
Usage:
    # Demo account (always start here)
    python run_live.py --instrument EURUSD

    # Specify a different model
    python run_live.py --instrument EURUSD --model models/best/best_model
"""

import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("live_trading.log"),
    ]
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Live Forex DRL Trader (MT5)")
    parser.add_argument("--instrument", default="EURUSD")
    parser.add_argument("--model",      default="models/best/best_model")
    parser.add_argument("--vec_norm",   default="models/vec_normalize.pkl")
    args = parser.parse_args()

    logger.info(f"Starting trader — {args.instrument}")
    logger.info("Make sure MetaTrader 5 is open and logged into your account.")

    confirm = input(
        "\nIs MetaTrader 5 open and logged into a DEMO account? (yes/no): "
    )
    if confirm.lower() != "yes":
        logger.info("Please open MT5 and log in first. Aborted.")
        return

    from live.trader import LiveTrader
    trader = LiveTrader(
        instrument    = args.instrument,
        model_path    = args.model,
        vec_norm_path = args.vec_norm,
    )
    trader.run()


if __name__ == "__main__":
    main()
