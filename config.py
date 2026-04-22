"""
config.py — Forex DRL Scalping Trader (v2, fully fixed)
"""

import os
from dataclasses import dataclass, field
from typing import List

# ─────────────────────────────────────────────
# MT5 CONNECTION
# ─────────────────────────────────────────────
@dataclass
class MT5Config:
    terminal_path: str = ""
    login:         int = 0
    password:      str = ""
    server:        str = ""

MT5_CONFIG = MT5Config(
    terminal_path = r"C:\Program Files\MetaTrader 5\terminal64.exe",
    login         = 7760310,
    password      = os.getenv("MT5_PASSWORD", ""),   # use env var, don't hardcode
    server        = "AMarkets-Demo",
)

# ─────────────────────────────────────────────
# TRADING UNIVERSE
# ─────────────────────────────────────────────
DEFAULT_INSTRUMENT = "EURUSD"
SUPPORTED_INSTRUMENTS = [
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD",
    "USDCAD", "USDCHF", "NZDUSD", "EURGBP",
]

# ─────────────────────────────────────────────
# DATA / TIMEFRAMES
# ─────────────────────────────────────────────
PRIMARY_GRANULARITY  = "M1"
CONTEXT_GRANULARITY  = "M5"
LOOKBACK_PRIMARY     = 30    # reduced from 60 — less noise, faster training
LOOKBACK_CONTEXT     = 10    # reduced from 20
TRAINING_BARS        = 50_000

# ─────────────────────────────────────────────
# ENVIRONMENT
# ─────────────────────────────────────────────
@dataclass
class EnvConfig:
    initial_balance:    float = 10_000.0
    max_position_pct:   float = 0.10
    spread_pips:        float = 0.3        # realistic EUR/USD spread
    pip_value:          float = 10.0       # USD per pip per standard lot
    lot_size:           float = 100_000.0
    min_lots:           float = 0.01
    max_lots:           float = 0.10       # slightly larger — better signal
    commission_per_lot: float = 0.0        # no commission during training
    reward_type:        str   = "pips"     # reward in pip units — clean signal
    sharpe_window:      int   = 50
    reward_scale:       float = 1.0        # no scaling needed — pips are natural units
    episode_length:     int   = 1_000      # shorter episodes = more resets = more diversity
    random_start:       bool  = True

ENV_CONFIG = EnvConfig()

# ─────────────────────────────────────────────
# RISK MANAGEMENT
# ─────────────────────────────────────────────
@dataclass
class RiskConfig:
    sl_pips:                  float = 0.0   # disabled during training
    tp_pips:                  float = 0.0   # disabled during training
    use_atr_stops:            bool  = False
    atr_sl_multiplier:        float = 1.5
    atr_tp_multiplier:        float = 2.5
    sizing_method:            str   = "fixed_frac"
    kelly_fraction:           float = 0.25
    vol_target_pct:           float = 0.01
    fixed_risk_pct:           float = 0.01
    max_daily_drawdown_pct:   float = 0.30  # generous during training
    max_open_trades:          int   = 1
    max_correlated_positions: int   = 1

RISK_CONFIG = RiskConfig()

# ─────────────────────────────────────────────
# PPO HYPERPARAMETERS (v2 — corrected)
# ─────────────────────────────────────────────
@dataclass
class PPOConfig:
    learning_rate:   float     = 5e-5      # back to default — works well
    n_steps:         int       = 2_048     # standard — updates every 2048 steps
    batch_size:      int       = 64        # smaller = more gradient updates per rollout
    n_epochs:        int       = 10        # standard
    gamma:           float     = 0.95      # FIXED: was 0.99, wrong for scalping
    gae_lambda:      float     = 0.95
    clip_range:      float     = 0.1       # back to default
    ent_coef:        float     = 0.01      # standard exploration
    vf_coef:         float     = 0.5
    max_grad_norm:   float     = 0.5       # standard
    net_arch:        List[int] = field(default_factory=lambda: [256, 128, 64])
    total_timesteps: int       = 1_000_000
    eval_freq:       int       = 10_000
    n_eval_episodes: int       = 5
    save_freq:       int       = 50_000

PPO_CONFIG = PPOConfig()

# ─────────────────────────────────────────────
# SAC HYPERPARAMETERS
# ─────────────────────────────────────────────
@dataclass
class SACConfig:
    learning_rate:   float     = 3e-4
    buffer_size:     int       = 100_000
    learning_starts: int       = 1_000
    batch_size:      int       = 256
    tau:             float     = 0.005
    gamma:           float     = 0.95      # also fixed
    train_freq:      int       = 1
    gradient_steps:  int       = 1
    ent_coef:        str       = "auto"
    net_arch:        List[int] = field(default_factory=lambda: [256, 128, 64])
    total_timesteps: int       = 1_000_000

SAC_CONFIG = SACConfig()

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
MODEL_DIR = "models/"
LOG_DIR   = "logs/"
DATA_DIR  = "data/cache/"
