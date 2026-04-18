"""
agents/ppo_agent.py — PPO agent (v2, fully fixed)

Key changes from v1:
- Removed broken LSTMFeatureExtractor (was 95% useless projection params)
- Use simple MlpPolicy with correct architecture
- VecNormalize only normalizes observations, NOT rewards (rewards already in pip units)
- Added proper SharpeMetricsCallback
- gamma=0.95 (correct for scalping, not 0.99)
"""

import os
import logging
import numpy as np
from typing import Optional

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback
)
from stable_baselines3.common.monitor import Monitor
import torch.nn as nn

from config import PPO_CONFIG, ENV_CONFIG, MODEL_DIR, LOG_DIR
from env.forex_env import ForexTradingEnv

logger = logging.getLogger(__name__)


class SharpeMetricsCallback(BaseCallback):
    """Logs Sharpe, max drawdown, and win rate during training."""

    def __init__(self, eval_env: ForexTradingEnv, eval_freq: int = 10_000, verbose: int = 1):
        super().__init__(verbose)
        self.eval_env  = eval_env
        self.eval_freq = eval_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            metrics = evaluate_agent(self.model, self.eval_env, n_episodes=3)
            self.logger.record("eval/sharpe_ratio",  metrics["sharpe"])
            self.logger.record("eval/max_drawdown",  metrics["max_dd"])
            self.logger.record("eval/win_rate",      metrics["win_rate"])
            self.logger.record("eval/total_return",  metrics["total_return"])
            self.logger.record("eval/avg_pips_per_step", metrics["avg_pips"])
            if self.verbose:
                logger.info(
                    f"Step {self.n_calls:,} | "
                    f"Sharpe: {metrics['sharpe']:.3f} | "
                    f"Ret: {metrics['total_return']:.2%} | "
                    f"MaxDD: {metrics['max_dd']:.2%} | "
                    f"WR: {metrics['win_rate']:.2%} | "
                    f"AvgPips: {metrics['avg_pips']:.4f}"
                )
        return True


def build_ppo_agent(
    train_env: ForexTradingEnv,
    eval_env: Optional[ForexTradingEnv] = None,
    cfg=PPO_CONFIG,
):
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR,   exist_ok=True)

    vec_env = DummyVecEnv([lambda: Monitor(train_env)])
    vec_env = VecNormalize(
        vec_env,
        norm_obs    = True,
        norm_reward = False,   # CRITICAL: do NOT normalize rewards — they're already in pip units
        clip_obs    = 5.0,
    )

    # Simple MLP — no broken LSTM extractor
    # net_arch defines actor and critic networks separately
    policy_kwargs = {
        "net_arch":      dict(pi=[256, 128, 64], vf=[256, 128, 64]),
        "activation_fn": nn.Tanh,   # Tanh works better than ELU for bounded obs
    }

    model = PPO(
        policy          = "MlpPolicy",
        env             = vec_env,
        learning_rate   = cfg.learning_rate,
        n_steps         = cfg.n_steps,
        batch_size      = cfg.batch_size,
        n_epochs        = cfg.n_epochs,
        gamma           = cfg.gamma,       # 0.95 in config
        gae_lambda      = cfg.gae_lambda,
        clip_range      = cfg.clip_range,
        ent_coef        = cfg.ent_coef,
        vf_coef         = cfg.vf_coef,
        max_grad_norm   = cfg.max_grad_norm,
        policy_kwargs   = policy_kwargs,
        tensorboard_log = LOG_DIR,
        device          = "cpu",
        verbose         = 1,
    )

    n_params = sum(p.numel() for p in model.policy.parameters())
    logger.info(f"PPO agent built | params: {n_params:,}")
    return model, vec_env


def train_ppo(model, vec_env, eval_env=None, cfg=PPO_CONFIG):
    callbacks = [
        CheckpointCallback(
            save_freq   = cfg.save_freq,
            save_path   = MODEL_DIR,
            name_prefix = "ppo_forex",
            verbose     = 1,
        ),
    ]

    if eval_env is not None:
        eval_vec = DummyVecEnv([lambda: Monitor(eval_env)])
        eval_vec = VecNormalize(eval_vec, norm_obs=True, norm_reward=False, training=False)

        callbacks += [
            EvalCallback(
                eval_vec,
                best_model_save_path = os.path.join(MODEL_DIR, "best"),
                log_path             = LOG_DIR,
                eval_freq            = cfg.eval_freq,
                n_eval_episodes      = cfg.n_eval_episodes,
                deterministic        = True,
                verbose              = 1,
            ),
            SharpeMetricsCallback(
                eval_env  = eval_env,
                eval_freq = cfg.eval_freq,
                verbose   = 1,
            ),
        ]

    logger.info(f"Starting training for {cfg.total_timesteps:,} timesteps...")
    model.learn(
        total_timesteps     = cfg.total_timesteps,
        callback            = callbacks,
        reset_num_timesteps = False,
        tb_log_name         = "PPO_Forex_v2",
    )

    model.save(os.path.join(MODEL_DIR, "ppo_forex_final"))
    vec_env.save(os.path.join(MODEL_DIR, "vec_normalize.pkl"))
    logger.info("Training complete.")
    return model


def evaluate_agent(model, env: ForexTradingEnv, n_episodes: int = 5) -> dict:
    """Evaluate agent and return meaningful metrics."""
    all_pips   = []
    all_equity = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done   = False
        ep_pips = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            ep_pips.append(info.get("net_pips", 0.0))
            done = terminated or truncated

        all_pips.extend(ep_pips)
        all_equity.append(env.balance)

    arr = np.array(all_pips)
    std = arr.std()

    # Annualized Sharpe (1-minute bars, 6.5 trading hours/day = 390 bars, 252 days)
    # For forex: ~24h trading = 1440 bars/day
    sharpe = float(arr.mean() / std * np.sqrt(1440 * 252)) if std > 0 else 0.0

    equity    = np.array(env.equity_curve)
    peak      = np.maximum.accumulate(equity)
    drawdowns = (equity - peak) / (peak + 1e-8)

    return {
        "sharpe":       sharpe,
        "max_dd":       float(drawdowns.min()),
        "win_rate":     float((arr > 0).mean()),
        "total_return": float((np.mean(all_equity) - ENV_CONFIG.initial_balance) / ENV_CONFIG.initial_balance),
        "avg_pips":     float(arr.mean()),
    }
