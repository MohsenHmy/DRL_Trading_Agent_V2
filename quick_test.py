"""
quick_test.py — Validates environment before training.
Does not require MT5 or any broker connection.
Run this after downloading data to confirm everything is working.
"""

import sys
import os
import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    print("=" * 60)
    print("ENVIRONMENT VALIDATION")
    print("=" * 60)

    # ── Check data ────────────────────────────────────────────────
    cache_1m = "data/cache/EURUSD_1m.parquet"
    cache_5m = "data/cache/EURUSD_5m.parquet"

    if not os.path.exists(cache_1m):
        print(f"✗ No cached data found at {cache_1m}")
        print("  Run: python data/downloader.py --source dukascopy --instruments EURUSD")
        sys.exit(1)

    df_1m = pd.read_parquet(cache_1m)
    df_5m = pd.read_parquet(cache_5m)
    print(f"✓ Data loaded: {len(df_1m):,} 1m bars | {len(df_5m):,} 5m bars")
    print(f"  Range: {df_1m.index[0].date()} → {df_1m.index[-1].date()}")

    # Check columns
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df_1m.columns]
    if missing:
        print(f"✗ Missing columns in 1m data: {missing}")
        print(f"  Got: {df_1m.columns.tolist()}")
        sys.exit(1)
    print(f"✓ Columns OK: {df_1m.columns.tolist()}")

    # ── Feature engineering ───────────────────────────────────────
    from data.preprocessor import add_features
    df_1m = add_features(df_1m)
    df_5m = add_features(df_5m, prefix="m5")
    print(f"✓ Features: {len(df_1m.columns)} cols in 1m | {len(df_5m.columns)} cols in 5m")

    # ── Build environment ─────────────────────────────────────────
    from env.forex_env import ForexTradingEnv
    from config import ENV_CONFIG

    env = ForexTradingEnv(df_1m, df_5m, mode="train")
    print(f"✓ Environment created")
    print(f"  Obs shape:    {env.observation_space.shape}")
    print(f"  Action space: {env.action_space.n} (0=short, 1=flat, 2=long)")

    # ── Random action test ────────────────────────────────────────
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape, "Obs shape mismatch"
    assert not np.any(np.isnan(obs)), "NaN in initial obs"

    rewards, steps_survived = [], 0
    for i in range(1000):
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        rewards.append(reward)
        steps_survived += 1
        if term or trunc:
            break

    print(f"\n--- Random action test (1000 steps) ---")
    print(f"  Steps survived: {steps_survived}")
    print(f"  Min reward:     {min(rewards):.4f}")
    print(f"  Max reward:     {max(rewards):.4f}")
    print(f"  Mean reward:    {np.mean(rewards):.4f}")
    print(f"  Final balance:  {env.balance:.2f}")

    errors = []
    if steps_survived < 500:
        errors.append(f"✗ Died at step {steps_survived} — wipeout threshold too tight")
    else:
        print(f"  ✓ Survived {steps_survived} steps")

    if max(rewards) <= 0:
        errors.append("✗ No positive rewards — agent cannot learn good behavior")
    else:
        print(f"  ✓ Positive rewards exist (max={max(rewards):.4f})")

    if min(rewards) == max(rewards):
        errors.append("✗ All rewards identical — reward function broken")
    else:
        print(f"  ✓ Reward variance OK (range={max(rewards)-min(rewards):.4f})")

    if np.any(np.isnan(obs)):
        errors.append("✗ NaN in observations")
    else:
        print(f"  ✓ No NaN in observations")

    # ── Reward sanity check ───────────────────────────────────────
    print(f"\n--- Reward sanity check ---")
    win_r  = env._compute_reward(5.0,  True)   # 5-pip win
    loss_r = env._compute_reward(-5.0, True)   # 5-pip loss
    print(f"  5-pip win reward:  {win_r:.4f}")
    print(f"  5-pip loss reward: {loss_r:.4f}")
    if win_r > loss_r:
        print(f"  ✓ Wins rewarded higher than losses")
    else:
        errors.append("✗ Win/loss reward not properly differentiated")

    # ── Data sufficiency check ────────────────────────────────────
    print(f"\n--- Data sufficiency ---")
    min_bars_needed = 50_000
    if len(df_1m) >= min_bars_needed:
        print(f"  ✓ {len(df_1m):,} bars — sufficient for walk-forward ({min_bars_needed:,} minimum)")
    else:
        print(f"  ⚠ Only {len(df_1m):,} bars — walk-forward needs {min_bars_needed:,}+")
        print(f"    Consider downloading more: python data/downloader.py --days 365")

    # ── Final verdict ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    if errors:
        print("FAILED — fix these before training:")
        for e in errors:
            print(f"  {e}")
        sys.exit(1)
    else:
        print("ALL CHECKS PASSED ✓")
        print("\nReady to train:")
        print("  python train.py --instrument EURUSD --timesteps 2000000 --from_cache")
        print("\nOr download more data first:")
        print("  python data/downloader.py --source dukascopy --instruments EURUSD GBPUSD --days 365")
    print("=" * 60)


if __name__ == "__main__":
    run_checks()
