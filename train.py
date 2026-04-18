"""
train.py — Training entry point
Usage:
    python train.py --instrument EUR_USD --agent ppo --timesteps 500000
"""

import argparse
import logging
import os
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train Forex DRL Scalping Agent")
    parser.add_argument("--instrument",  default="EUR_USD",   help="OANDA instrument")
    parser.add_argument("--agent",       default="ppo",        choices=["ppo", "sac"])
    parser.add_argument("--timesteps",   default=500_000,      type=int)
    parser.add_argument("--n_bars",      default=50_000,       type=int,  help="Training bars to fetch")
    parser.add_argument("--from_cache",  action="store_true",  help="Load data from cache instead of OANDA")
    args = parser.parse_args()

    os.makedirs("models/", exist_ok=True)
    os.makedirs("logs/",   exist_ok=True)
    os.makedirs("data/cache/", exist_ok=True)

    # ── 1. Data ───────────────────────────────────────────────────────────
    cache_1m = f"data/cache/{args.instrument}_1m.parquet"
    cache_5m = f"data/cache/{args.instrument}_5m.parquet"

    if args.from_cache and os.path.exists(cache_1m):
        logger.info("Loading data from cache...")
        df_1m = pd.read_parquet(cache_1m)
        df_5m = pd.read_parquet(cache_5m)
    else:
        logger.info(f"Fetching {args.n_bars} bars from OANDA for {args.instrument}...")
        from data.mt5_feed import MT5Feed
        feed = MT5Feed()
        data = feed.get_training_data(args.instrument, n_bars=args.n_bars)
        df_1m, df_5m = data["M1"], data["M5"]
        df_1m.to_parquet(cache_1m)
        df_5m.to_parquet(cache_5m)
        logger.info(f"Data cached → {cache_1m}")

    # ── 2. Feature engineering ────────────────────────────────────────────
    from data.preprocessor import add_features
    logger.info("Computing features...")
    df_1m = add_features(df_1m)
    df_5m = add_features(df_5m, prefix="m5")

    # ── 3. Train / eval split (80/20) ─────────────────────────────────────
    split     = int(len(df_1m) * 0.8)
    train_1m  = df_1m.iloc[:split]
    eval_1m   = df_1m.iloc[split:]
    train_5m  = df_5m[df_5m.index <= train_1m.index[-1]]
    eval_5m   = df_5m[df_5m.index > train_1m.index[-1]]

    logger.info(f"Train: {len(train_1m):,} bars | Eval: {len(eval_1m):,} bars")

    # ── 4. Build environments ─────────────────────────────────────────────
    from env.forex_env import ForexTradingEnv
    train_env = ForexTradingEnv(train_1m, train_5m, mode="train")
    eval_env  = ForexTradingEnv(eval_1m, eval_5m,  mode="eval")

    # ── 5. Build & train agent ────────────────────────────────────────────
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
    logger.info("  1. Review TensorBoard logs: tensorboard --logdir logs/")
    logger.info("  2. Run backtest: python backtest/engine.py")
    logger.info("  3. Paper trade: OANDA_PRACTICE=true python run_live.py")


if __name__ == "__main__":
    main()
