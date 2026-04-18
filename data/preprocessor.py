"""
data/preprocessor.py — Feature engineering for the DRL state space
Computes technical indicators across both 1m and 5m timeframes.
"""

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD, EMAIndicator, ADXIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from ta.volume import OnBalanceVolumeIndicator


def add_features(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """
    Adds a rich set of technical features to an OHLCV DataFrame.
    All features are normalised / stationary where possible.

    Returned columns (with optional prefix):
    - Price-derived: returns, log_returns, hl_range, body_size
    - Momentum: rsi, stoch_k, stoch_d, macd, macd_signal, macd_diff
    - Trend: ema9_dist, ema21_dist, ema50_dist, adx, adx_pos, adx_neg
    - Volatility: atr_pct, bb_width, bb_pct
    - Volume: obv_norm
    - Time: hour_sin, hour_cos, dow_sin, dow_cos  (session/day-of-week encoding)
    """
    df = df.copy()
    c = df["close"]
    h = df["high"]
    l = df["low"]
    o = df["open"]
    v = df["volume"]

    # ── Price-derived ──────────────────────────────────────────────────────
    df["returns"]      = c.pct_change()
    df["log_returns"]  = np.log(c / c.shift(1))
    df["hl_range"]     = (h - l) / c        # normalised candle range
    df["body_size"]    = (c - o).abs() / c  # normalised body size
    df["body_dir"]     = np.sign(c - o)     # +1 bullish, -1 bearish, 0 doji

    # ── Momentum ──────────────────────────────────────────────────────────
    df["rsi"]          = RSIIndicator(c, window=14).rsi() / 100.0  # → [0,1]

    stoch              = StochasticOscillator(h, l, c, window=14, smooth_window=3)
    df["stoch_k"]      = stoch.stoch() / 100.0
    df["stoch_d"]      = stoch.stoch_signal() / 100.0

    macd_ind           = MACD(c, window_slow=26, window_fast=12, window_sign=9)
    macd_vals          = macd_ind.macd()
    df["macd"]         = macd_vals / c         # price-normalised
    df["macd_signal"]  = macd_ind.macd_signal() / c
    df["macd_diff"]    = macd_ind.macd_diff() / c

    # ── Trend ─────────────────────────────────────────────────────────────
    for w in [9, 21, 50]:
        ema = EMAIndicator(c, window=w).ema_indicator()
        df[f"ema{w}_dist"] = (c - ema) / c   # distance from EMA (normalised)

    adx                = ADXIndicator(h, l, c, window=14)
    df["adx"]          = adx.adx() / 100.0
    df["adx_pos"]      = adx.adx_pos() / 100.0
    df["adx_neg"]      = adx.adx_neg() / 100.0

    # ── Volatility ────────────────────────────────────────────────────────
    atr                = AverageTrueRange(h, l, c, window=14).average_true_range()
    df["atr_pct"]      = atr / c             # ATR as % of price (key feature!)

    bb                 = BollingerBands(c, window=20, window_dev=2)
    df["bb_width"]     = (bb.bollinger_hband() - bb.bollinger_lband()) / c
    df["bb_pct"]       = bb.bollinger_pband()  # position within bands [0,1]

    # ── Volume ────────────────────────────────────────────────────────────
    obv                = OnBalanceVolumeIndicator(c, v).on_balance_volume()
    # Normalise OBV to rolling z-score
    obv_roll_mean      = obv.rolling(50).mean()
    obv_roll_std       = obv.rolling(50).std().replace(0, 1)
    df["obv_norm"]     = (obv - obv_roll_mean) / obv_roll_std

    # ── Time features (circular encoding) ─────────────────────────────────
    if hasattr(df.index, "hour"):
        hour              = df.index.hour + df.index.minute / 60
        df["hour_sin"]    = np.sin(2 * np.pi * hour / 24)
        df["hour_cos"]    = np.cos(2 * np.pi * hour / 24)
        dow               = df.index.dayofweek.astype(float)
        df["dow_sin"]     = np.sin(2 * np.pi * dow / 5)
        df["dow_cos"]     = np.cos(2 * np.pi * dow / 5)

    # ── Clean up ──────────────────────────────────────────────────────────
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    if prefix:
        feature_cols = [col for col in df.columns if col not in ["open","high","low","close","volume"]]
        df = df.rename(columns={col: f"{prefix}_{col}" for col in feature_cols})

    return df


def get_feature_columns(prefix: str = "") -> list:
    """Returns the list of feature column names (for obs space sizing)."""
    base = [
        "returns", "log_returns", "hl_range", "body_size", "body_dir",
        "rsi", "stoch_k", "stoch_d", "macd", "macd_signal", "macd_diff",
        "ema9_dist", "ema21_dist", "ema50_dist", "adx", "adx_pos", "adx_neg",
        "atr_pct", "bb_width", "bb_pct", "obv_norm",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    ]
    if prefix:
        return [f"{prefix}_{c}" for c in base]
    return base


N_FEATURES_1M  = len(get_feature_columns())
N_FEATURES_5M  = len(get_feature_columns("m5"))
TOTAL_FEATURES = N_FEATURES_1M + N_FEATURES_5M
