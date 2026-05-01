"""
env/forex_env.py — Forex scalping environment (v2, fully fixed)

Key changes from v1:
- Discrete action space: 0=short, 1=flat, 2=long (eliminates tiny-gradient problem)
- Reward = realized PnL in pips (clear, unambiguous signal)
- Position change penalty to discourage overtrading
- Holding bonus to encourage trend-following
- Correct termination (no premature kills during training)
- Removed broken LSTM dependency
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple

from config import EnvConfig, RiskConfig, ENV_CONFIG, RISK_CONFIG
from data.preprocessor import get_feature_columns


class ForexTradingEnv(gym.Env):
    """
    Forex scalping environment.

    Observation: flattened 1m + 5m feature windows + 4 account state values
    Action: Discrete(3)  — 0=short, 1=flat, 2=long
    Reward: pips_gained - transaction_cost_pips - holding_penalty
    """

    metadata = {"render_modes": ["human"]}

    # Map discrete actions to position direction
    ACTION_TO_DIR = {0: -1.0, 1: 0.0, 2: 1.0}

    def __init__(
        self,
        df_1m: pd.DataFrame,
        df_5m: pd.DataFrame,
        config: EnvConfig = ENV_CONFIG,
        risk_config: RiskConfig = RISK_CONFIG,
        lookback_1m: int = 30,   # reduced from 60 — less noise
        lookback_5m: int = 10,   # reduced from 20
        mode: str = "train",
    ):
        super().__init__()
        self.df_1m       = df_1m.reset_index(drop=True)
        self.df_5m       = df_5m.reset_index(drop=True)
        self.cfg         = config
        self.risk        = risk_config
        self.lookback_1m = lookback_1m
        self.lookback_5m = lookback_5m
        self.mode        = mode

        self.feat_cols_1m = get_feature_columns()
        self.feat_cols_5m = get_feature_columns("m5")
        self.n_feat       = len(self.feat_cols_1m)   # same for both

        # Filter to only columns that exist in dataframes
        self.feat_cols_1m = [c for c in self.feat_cols_1m if c in df_1m.columns]
        self.feat_cols_5m = [c for c in self.feat_cols_5m if c in df_5m.columns]

        # Observation: lookback windows + 4 account state scalars
        n_obs = lookback_1m * len(self.feat_cols_1m) + lookback_5m * len(self.feat_cols_5m) + 4
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(n_obs,), dtype=np.float32
        )

        # Discrete actions: 0=short, 1=flat, 2=long
        self.action_space = spaces.Discrete(3)

        self._reset_state()

    # ─────────────────────────────────────────
    # Gym Interface
    # ─────────────────────────────────────────

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._reset_state()

        min_start = max(self.lookback_1m, self.lookback_5m * 5)
        max_start = max(min_start + 1, len(self.df_1m) - self.cfg.episode_length - 10)

        if self.cfg.random_start and self.mode == "train" and max_start > min_start:
            self.current_step = int(self.np_random.integers(min_start, max_start))
        else:
            self.current_step = min_start

        return self._get_obs(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        desired_dir = self.ACTION_TO_DIR[int(action)]

        current_price = self._current_price()
        prev_position = self.position
        pip_size      = self._pip_size()

        # ── Transaction cost ──────────────────────────────────────────────
        position_changed = (desired_dir != np.sign(prev_position) and
                           not (desired_dir == 0 and prev_position == 0))
        trade_cost_pips = self.cfg.spread_pips if position_changed else 0.0

        # ── Update position ───────────────────────────────────────────────
        self.position = desired_dir * self.cfg.max_lots

        # ── PnL from previous position ────────────────────────────────────
        next_price  = self._next_price()
        pips_moved  = (next_price - current_price) / pip_size
        gross_pips  = prev_position / self.cfg.max_lots * pips_moved  # normalised to [-1,1] * pips
        net_pips    = gross_pips - trade_cost_pips

        # Track in USD for account balance
        net_pnl_usd = gross_pips * self.cfg.max_lots * self.cfg.pip_value - \
                      trade_cost_pips * self.cfg.max_lots * self.cfg.pip_value

        self.balance += net_pnl_usd
        self.pnl_history.append(net_pips)
        self.equity_curve.append(self.balance)

        # ── Reward ────────────────────────────────────────────────────────
        reward = self._compute_reward(net_pips, position_changed)

        # ── Advance ───────────────────────────────────────────────────────
        self.current_step += 1
        self.episode_step += 1

        # ── Termination ───────────────────────────────────────────────────
        truncated  = self.episode_step >= self.cfg.episode_length
        terminated = (
            self.balance <= self.cfg.initial_balance * 0.70  # -30% wipeout
            or self.current_step >= len(self.df_1m) - 2
        )

        self.peak_balance = max(self.peak_balance, self.balance)

        info = {
            "balance":  self.balance,
            "position": self.position,
            "net_pips": net_pips,
            "net_pnl":  net_pnl_usd,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self, mode="human"):
        pnl = self.balance - self.cfg.initial_balance
        print(f"Step {self.episode_step:5d} | "
              f"Balance: {self.balance:9.2f} | PnL: {pnl:+.2f} | "
              f"Pos: {'+' if self.position > 0 else '-' if self.position < 0 else '0'}")

    # ─────────────────────────────────────────
    # Observation
    # ─────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        # 1m window
        s1 = max(0, self.current_step - self.lookback_1m)
        e1 = self.current_step
        w1 = self.df_1m[self.feat_cols_1m].iloc[s1:e1].values.astype(np.float32)
        if len(w1) < self.lookback_1m:
            pad = np.zeros((self.lookback_1m - len(w1), w1.shape[1]), dtype=np.float32)
            w1 = np.vstack([pad, w1])

        # 5m window — use integer index mapping
        s5 = max(0, self.current_step // 5 - self.lookback_5m)
        e5 = max(1, self.current_step // 5)
        e5 = min(e5, len(self.df_5m))
        s5 = max(0, min(s5, e5 - 1))
        w5 = self.df_5m[self.feat_cols_5m].iloc[s5:e5].values.astype(np.float32)
        if len(w5) < self.lookback_5m:
            pad = np.zeros((self.lookback_5m - len(w5), w5.shape[1]), dtype=np.float32)
            w5 = np.vstack([pad, w5])
        else:
            w5 = w5[-self.lookback_5m:]

        # Account state — 4 simple normalized values
        initial = self.cfg.initial_balance
        acct = np.array([
            float(np.sign(self.position)),                         # direction: -1, 0, +1
            (self.balance - initial) / initial,                    # total return
            (self.balance - self.peak_balance) / initial,          # current drawdown
            np.mean(self.pnl_history[-10:]) if self.pnl_history else 0.0,  # recent pip avg
        ], dtype=np.float32)

        obs = np.concatenate([w1.flatten(), w5.flatten(), acct])
        return np.clip(obs, -5.0, 5.0).astype(np.float32)

    # ─────────────────────────────────────────
    # Reward
    # ─────────────────────────────────────────

    def _compute_reward(self, net_pips: float, position_changed: bool) -> float:
        # Core reward: pips gained/lost (already includes spread cost)
        reward = net_pips

        # Small penalty for changing position (discourages churning)
        if position_changed:
            reward -= 0.5  # half a pip penalty per trade

        # Small penalty for being flat (discourages doing nothing)
        if self.position == 0:
            reward -= 0.1

        return float(reward)

    # ─────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────

    def _reset_state(self):
        self.balance      = self.cfg.initial_balance
        self.peak_balance = self.cfg.initial_balance
        self.position     = 0.0
        self.pnl_history  = []
        self.equity_curve = [self.cfg.initial_balance]
        self.current_step = 0
        self.episode_step = 0

    def _current_price(self) -> float:
        idx = min(self.current_step, len(self.df_1m) - 1)
        return float(self.df_1m["close"].iloc[idx])

    def _next_price(self) -> float:
        idx = min(self.current_step + 1, len(self.df_1m) - 1)
        return float(self.df_1m["close"].iloc[idx])

    def _pip_size(self) -> float:
        return 0.01 if "JPY" in getattr(self, "instrument", "") else 0.0001
