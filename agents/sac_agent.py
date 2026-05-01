"""
agents/sac_agent.py — SAC agent (alternative to PPO)
SAC is often better for continuous action spaces and sample efficiency.
Use when: you have a replay buffer budget and want faster convergence.
"""

import os
import logging
import numpy as np

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
import torch.nn as nn

from config import SAC_CONFIG, MODEL_DIR, LOG_DIR
from env.forex_env import ForexTradingEnv

logger = logging.getLogger(__name__)


def build_sac_agent(train_env: ForexTradingEnv, cfg=SAC_CONFIG):
    vec_env = DummyVecEnv([lambda: Monitor(train_env)])
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    policy_kwargs = {
        "net_arch": cfg.net_arch,
        "activation_fn": nn.ELU,
    }

    model = SAC(
        policy          = "MlpPolicy",
        env             = vec_env,
        learning_rate   = cfg.learning_rate,
        buffer_size     = cfg.buffer_size,
        learning_starts = cfg.learning_starts,
        batch_size      = cfg.batch_size,
        tau             = cfg.tau,
        gamma           = cfg.gamma,
        train_freq      = cfg.train_freq,
        gradient_steps  = cfg.gradient_steps,
        ent_coef        = cfg.ent_coef,
        policy_kwargs   = policy_kwargs,
        tensorboard_log = LOG_DIR,
        verbose         = 1,
    )

    logger.info(f"SAC agent built")
    return model, vec_env


def train_sac(model: SAC, vec_env, eval_env=None, cfg=SAC_CONFIG) -> SAC:
    os.makedirs(MODEL_DIR, exist_ok=True)

    callbacks = [
        CheckpointCallback(
            save_freq   = 50_000,
            save_path   = MODEL_DIR,
            name_prefix = "sac_forex",
        ),
    ]
    if eval_env:
        eval_vec = DummyVecEnv([lambda: Monitor(eval_env)])
        eval_vec = VecNormalize(eval_vec, norm_obs=True, norm_reward=False, training=False)
        callbacks.append(EvalCallback(
            eval_vec,
            best_model_save_path = os.path.join(MODEL_DIR, "best_sac"),
            eval_freq            = 10_000,
            n_eval_episodes      = 5,
            deterministic        = True,
        ))

    model.learn(
        total_timesteps = cfg.total_timesteps,
        callback        = callbacks,
        tb_log_name     = "SAC_Forex_Scalper",
    )
    model.save(os.path.join(MODEL_DIR, "sac_forex_final"))
    vec_env.save(os.path.join(MODEL_DIR, "sac_vec_normalize.pkl"))
    return model
