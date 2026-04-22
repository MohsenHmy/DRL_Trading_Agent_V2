"""
quick_test.py — Validates the environment before training
Run this first. All checks must pass before training.
"""

import sys
import numpy as np
import pandas as pd
import os
import MetaTrader5 as mt5
mt5.initialize()
symbols = mt5.symbols_get()
forex = [s.name for s in symbols if "EUR" in s.name and "USD" in s.name]
print("EUR/USD symbols available:", forex)

# Also check what data we can actually get
rates = mt5.copy_rates_from_pos("EURUSD", mt5.TIMEFRAME_M1, 0, 10)
print("EURUSD M1 test:", rates)
mt5.shutdown()

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def run_checks():
    print("=" * 60)
    print("ENVIRONMENT VALIDATION")
    print("=" * 60)

    # Load data
    try:
        df_1m = pd.read_parquet("data/cache/EURUSD_1m.parquet")
        df_5m = pd.read_parquet("data/cache/EURUSD_5m.parquet")
        print(f"✓ Data loaded: {len(df_1m):,} 1m bars, {len(df_5m):,} 5m bars")
    except Exception as e:
        print(f"✗ Data load failed: {e}")
        sys.exit(1)

    from data.preprocessor import add_features
    df_1m = add_features(df_1m)
    df_5m = add_features(df_5m, prefix="m5")
    print(f"✓ Features computed: {len(df_1m.columns)} cols in 1m")

    from env.forex_env import ForexTradingEnv
    from config import ENV_CONFIG

    env = ForexTradingEnv(df_1m, df_5m, mode="train")
    print(f"✓ Environment created")
    print(f"  Obs space: {env.observation_space.shape}")
    print(f"  Action space: {env.action_space.n} discrete actions (0=short,1=flat,2=long)")

    # Check 1: episode survival with random actions
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape, "Obs shape mismatch"
    assert not np.any(np.isnan(obs)), "NaN in initial obs"

    rewards = []
    steps_survived = 0
    for i in range(1000):
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        rewards.append(reward)
        steps_survived += 1
        if term or trunc:
            break

    print(f"\n--- Random Action Test (1000 steps max) ---")
    print(f"  Steps survived:  {steps_survived}")
    print(f"  Min reward:      {min(rewards):.4f}")
    print(f"  Max reward:      {max(rewards):.4f}")
    print(f"  Mean reward:     {np.mean(rewards):.4f}")
    print(f"  Final balance:   {env.balance:.2f}")
    print(f"  PnL history len: {len(env.pnl_history)}")

    # Critical checks
    errors = []

    if steps_survived < 500:
        errors.append(f"✗ Died at step {steps_survived} — wipeout threshold too tight")
    else:
        print(f"  ✓ Survived {steps_survived} steps")

    if max(rewards) <= 0:
        errors.append("✗ Max reward is 0 or negative — agent CANNOT learn good behavior")
    else:
        print(f"  ✓ Positive rewards exist (max={max(rewards):.4f})")

    if min(rewards) == max(rewards):
        errors.append("✗ All rewards identical — reward function broken")
    else:
        print(f"  ✓ Reward variance exists")

    if np.any(np.isnan(obs)):
        errors.append("✗ NaN in observation")
    else:
        print(f"  ✓ No NaN in observations")

    reward_range = max(rewards) - min(rewards)
    if reward_range < 0.5:
        errors.append(f"✗ Reward range too small ({reward_range:.4f}) — agent will struggle to learn")
    else:
        print(f"  ✓ Reward range healthy ({reward_range:.4f})")

    # Check 2: action distribution test
    print(f"\n--- Action Effect Test ---")
    env.reset()
    # Force long for 10 steps, check reward
    env.current_step = 100
    long_rewards = []
    short_rewards = []
    for step in range(100, 200):
        env.current_step = step
        env.episode_step = step - 100
        env.position = 0.0
        r_long = env._compute_reward(5.0, True)   # won 5 pips
        r_short = env._compute_reward(-5.0, True)  # lost 5 pips
        long_rewards.append(r_long)
        short_rewards.append(r_short)

    print(f"  5-pip win reward:  {np.mean(long_rewards):.4f}")
    print(f"  5-pip loss reward: {np.mean(short_rewards):.4f}")
    if np.mean(long_rewards) > np.mean(short_rewards):
        print(f"  ✓ Reward correctly higher for wins than losses")
    else:
        errors.append("✗ Reward does not distinguish wins from losses")

    # Check 3: obs consistency
    print(f"\n--- Observation Consistency ---")
    env2 = ForexTradingEnv(df_1m, df_5m, mode="train")
    obs1, _ = env2.reset()
    obs2, _ = env2.reset()
    if not np.array_equal(obs1, obs2):
        print(f"  ✓ Random start produces different observations")
    else:
        print(f"  ⚠ Same obs on two resets (random_start may not be working)")

    print("\n" + "=" * 60)
    if errors:
        print("FAILED — Fix these issues before training:")
        for e in errors:
            print(f"  {e}")
        sys.exit(1)
    else:
        print("ALL CHECKS PASSED — Ready to train!")
        print("\nRun: python train.py --instrument EURUSD --timesteps 1000000 --from_cache")
    print("=" * 60)


if __name__ == "__main__":
    run_checks()
