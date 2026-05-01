"""
train.py — Training entry point (v3 — broker-independent)
Usage:
    # First time: download data
    python data/downloader.py --source dukascopy --instruments EURUSD --days 180

    # Train using cached data
    python train.py --instrument EURUSD --timesteps 2000000 --from_cache

    # Download + train in one step
    python train.py --instrument EURUSD --timesteps 2000000 --source dukascopy
"""

import argparse
import logging
import os
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train Forex DRL Scalping Agent")
    parser.add_argument("--instrument",  default="EURUSD",      help="e.g. EURUSD, GBPUSD")
    parser.add_argument("--agent",       default="ppo",          choices=["ppo", "sac"])
    parser.add_argument("--timesteps",   default=2_000_000,      type=int)
    parser.add_argument("--from_cache",  action="store_true",    help="Use cached data only")
    parser.add_argument("--source",      default="dukascopy",    choices=["dukascopy", "yfinance", "mt5"])
    parser.add_argument("--days",        default=180,            type=int, help="Days of history to download")
    args = parser.parse_args()

    os.makedirs("models/", exist_ok=True)
    os.makedirs("logs/",   exist_ok=True)
    os.makedirs("data/cache/", exist_ok=True)

    # ── 1. Data ───────────────────────────────────────────────────────────
    sym      = args.instrument.replace("_", "").upper()   # normalize: EUR_USD → EURUSD
    cache_1m = f"data/cache/{sym}_1m.parquet"
    cache_5m = f"data/cache/{sym}_5m.parquet"

    if args.from_cache and os.path.exists(cache_1m):
        logger.info("Loading data from cache...")
        df_1m = pd.read_parquet(cache_1m)
        df_5m = pd.read_parquet(cache_5m)
        logger.info(f"  {len(df_1m):,} 1m bars | {len(df_5m):,} 5m bars")

    elif args.source == "mt5":
        # MT5 path — requires MetaTrader 5 to be running
        logger.info(f"Fetching data from MT5 for {sym}...")
        from data.mt5_feed import MT5Feed
        feed = MT5Feed()
        data = feed.get_training_data(sym, n_bars=200_000)
        df_1m, df_5m = data["M1"], data["M5"]
        df_1m.to_parquet(cache_1m)
        df_5m.to_parquet(cache_5m)
        logger.info(f"Data cached → {cache_1m}")

    else:
        # Dukascopy or yfinance — no broker needed
        logger.info(f"Downloading {sym} data from {args.source} ({args.days} days)...")
        from data.downloader import download_and_cache
        results = download_and_cache(
            instruments   = [sym],
            source        = args.source,
            days          = args.days,
            force_refresh = not args.from_cache,
        )
        if sym not in results:
            raise RuntimeError(f"Failed to download data for {sym}. Check logs above.")
        df_1m = results[sym]["M1"]
        df_5m = results[sym]["M5"]

    # ── 2. Validate data ──────────────────────────────────────────────────
    assert len(df_1m) > 5000, f"Too few bars: {len(df_1m)}. Need at least 5000."
    assert all(c in df_1m.columns for c in ["open","high","low","close","volume"]), \
        f"Missing columns. Got: {df_1m.columns.tolist()}"
    logger.info(f"Data range: {df_1m.index[0].date()} → {df_1m.index[-1].date()}")

    # ── 3. Feature engineering ────────────────────────────────────────────
    from data.preprocessor import add_features
    logger.info("Computing features...")
    df_1m = add_features(df_1m)
    df_5m = add_features(df_5m, prefix="m5")

    # ── 4. Train / eval split (80/20) ─────────────────────────────────────
    split    = int(len(df_1m) * 0.8)
    train_1m = df_1m.iloc[:split]
    eval_1m  = df_1m.iloc[split:]
    train_5m = df_5m[df_5m.index <= train_1m.index[-1]]
    eval_5m  = df_5m[df_5m.index > train_1m.index[-1]]

    logger.info(f"Train: {len(train_1m):,} bars | Eval: {len(eval_1m):,} bars")

    # ── 5. Build environments ─────────────────────────────────────────────
    from env.forex_env import ForexTradingEnv
    train_env = ForexTradingEnv(train_1m, train_5m, mode="train")
    eval_env  = ForexTradingEnv(eval_1m,  eval_5m,  mode="eval")

    # ── 6. Train agent ────────────────────────────────────────────────────
    if args.agent == "ppo":
        from agents.ppo_agent import build_ppo_agent, train_ppo
        from config import PPO_CONFIG
        PPO_CONFIG.total_timesteps = args.timesteps
        model, vec_env = build_ppo_agent(train_env, eval_env)
        model = train_ppo(model, vec_env, eval_env, cfg=PPO_CONFIG)
    else:
        from agents.sac_agent import build_sac_agent, train_sac
        from config import SAC_CONFIG
        SAC_CONFIG.total_timesteps = args.timesteps
        model, vec_env = build_sac_agent(train_env, cfg=SAC_CONFIG)
        model = train_sac(model, vec_env, eval_env, cfg=SAC_CONFIG)

    logger.info("✅  Training complete!")
    logger.info("Next steps:")
    logger.info("  1. Monitor: tensorboard --logdir logs/")
    logger.info("  2. Backtest: python backtest/engine.py")
    logger.info("  3. Live trade: python run_live.py --instrument EURUSD")


if __name__ == "__main__":
    main()
