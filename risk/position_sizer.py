"""
risk/position_sizer.py — Advanced position sizing
Combines fractional Kelly criterion with volatility targeting.
Used by the live trader to translate the agent's [-1,1] signal into actual lots.
"""

import numpy as np
import pandas as pd
from typing import Optional
from dataclasses import dataclass

from config import RISK_CONFIG, ENV_CONFIG


@dataclass
class SizingResult:
    lots: float
    risk_usd: float
    sl_price: float
    tp_price: float
    rationale: str


class PositionSizer:
    """
    Translates an agent action signal ∈ [-1, 1] into a concrete lot size,
    applying Kelly criterion + volatility scaling + hard risk limits.

    Flow:
      1. Compute base size via method (kelly / vol_target / fixed_frac)
      2. Scale by |action signal|
      3. Apply account-level caps
      4. Compute SL/TP prices using ATR
    """

    def __init__(self, cfg=RISK_CONFIG, env_cfg=ENV_CONFIG):
        self.cfg     = cfg
        self.env_cfg = env_cfg

    def compute(
        self,
        action_signal: float,       # ∈ [-1, 1] from the DRL agent
        balance: float,             # current account balance (USD)
        current_price: float,
        atr: float,                 # current ATR (price units)
        win_rate: Optional[float] = None,   # rolling win rate for Kelly
        avg_win: Optional[float]  = None,   # avg win in pips
        avg_loss: Optional[float] = None,   # avg loss in pips
        instrument: str = "EUR_USD",
    ) -> SizingResult:

        direction = np.sign(action_signal)
        if direction == 0:
            return SizingResult(0.0, 0.0, 0.0, 0.0, "flat signal")

        # ── 1. Base lot size ──────────────────────────────────────────────
        if self.cfg.sizing_method == "kelly" and all(
            v is not None for v in [win_rate, avg_win, avg_loss]
        ):
            base_lots = self._kelly_lots(balance, current_price, win_rate, avg_win, avg_loss, instrument)
            method    = "kelly"

        elif self.cfg.sizing_method == "vol_target":
            base_lots = self._vol_target_lots(balance, atr, current_price, instrument)
            method    = "vol_target"

        else:
            base_lots = self._fixed_frac_lots(balance, atr, instrument)
            method    = "fixed_frac"

        # ── 2. Scale by signal strength ───────────────────────────────────
        scaled_lots = base_lots * abs(action_signal)

        # ── 3. Apply hard caps ────────────────────────────────────────────
        lots = float(np.clip(
            scaled_lots,
            self.env_cfg.min_lots,
            min(self.env_cfg.max_lots, self._max_lots_by_balance(balance, current_price, instrument))
        ))
        lots = round(lots, 2)  # OANDA minimum step 0.01

        # ── 4. Compute SL / TP prices ─────────────────────────────────────
        pip_size = 0.01 if "JPY" in instrument else 0.0001

        if self.cfg.use_atr_stops:
            sl_pips = atr / pip_size * self.cfg.atr_sl_multiplier
            tp_pips = atr / pip_size * self.cfg.atr_tp_multiplier
        else:
            sl_pips = self.cfg.sl_pips
            tp_pips = self.cfg.tp_pips

        if direction > 0:  # long
            sl_price = current_price - sl_pips * pip_size
            tp_price = current_price + tp_pips * pip_size
        else:              # short
            sl_price = current_price + sl_pips * pip_size
            tp_price = current_price - tp_pips * pip_size

        risk_usd = lots * sl_pips * self.env_cfg.pip_value

        return SizingResult(
            lots      = lots * direction,
            risk_usd  = risk_usd,
            sl_price  = sl_price,
            tp_price  = tp_price,
            rationale = f"{method} | base={base_lots:.3f} | scaled={scaled_lots:.3f} | final={lots:.3f}",
        )

    # ─────────────────────────────────────────
    # Sizing Methods
    # ─────────────────────────────────────────

    def _kelly_lots(
        self,
        balance: float,
        price: float,
        win_rate: float,
        avg_win_pips: float,
        avg_loss_pips: float,
        instrument: str,
    ) -> float:
        """
        Fractional Kelly criterion.
        f* = (W/L * p - (1-p)) / (W/L)
        where p = win_rate, W = avg_win_pips, L = avg_loss_pips
        """
        if avg_loss_pips < 1e-6:
            return self.env_cfg.min_lots

        r = avg_win_pips / avg_loss_pips   # reward/risk ratio
        kelly = (r * win_rate - (1 - win_rate)) / r
        kelly = max(0.0, kelly * self.cfg.kelly_fraction)  # fractional Kelly

        # Convert Kelly fraction → lots
        pip_size  = 0.01 if "JPY" in instrument else 0.0001
        pip_value = self.env_cfg.pip_value
        risk_usd  = kelly * balance
        lots      = risk_usd / (avg_loss_pips * pip_value)
        return lots

    def _vol_target_lots(
        self, balance: float, atr: float, price: float, instrument: str
    ) -> float:
        """
        Size to hit a target daily volatility contribution.
        lots = (balance * vol_target) / (daily_vol_per_lot)
        """
        pip_size        = 0.01 if "JPY" in instrument else 0.0001
        daily_vol_pips  = (atr / pip_size) * np.sqrt(1440)  # scale 1m ATR → daily
        daily_vol_usd   = daily_vol_pips * self.env_cfg.pip_value

        if daily_vol_usd < 1e-6:
            return self.env_cfg.min_lots

        target_usd = balance * self.cfg.vol_target_pct
        return target_usd / daily_vol_usd

    def _fixed_frac_lots(self, balance: float, atr: float, instrument: str) -> float:
        """Simple fixed fraction of equity at risk per trade."""
        pip_size  = 0.01 if "JPY" in instrument else 0.0001
        sl_pips   = (atr / pip_size) * self.cfg.atr_sl_multiplier if self.cfg.use_atr_stops else self.cfg.sl_pips
        risk_usd  = balance * self.cfg.fixed_risk_pct
        pip_value = self.env_cfg.pip_value
        return risk_usd / (sl_pips * pip_value)

    def _max_lots_by_balance(self, balance: float, price: float, instrument: str) -> float:
        """Cap lots so we never risk more than max_position_pct of balance."""
        max_margin = balance * self.env_cfg.max_position_pct
        lot_value  = self.env_cfg.lot_size * price
        leverage   = 50.0  # typical forex leverage
        return (max_margin * leverage) / lot_value


class RollingTradeStats:
    """
    Tracks rolling win rate, avg win/loss for Kelly sizing.
    Feed it trade results as they close.
    """

    def __init__(self, window: int = 50):
        self.window  = window
        self.results = []  # list of (pnl_pips: float)

    def record(self, pnl_pips: float):
        self.results.append(pnl_pips)
        if len(self.results) > self.window:
            self.results.pop(0)

    @property
    def win_rate(self) -> float:
        if not self.results:
            return 0.5
        return sum(1 for r in self.results if r > 0) / len(self.results)

    @property
    def avg_win_pips(self) -> float:
        wins = [r for r in self.results if r > 0]
        return np.mean(wins) if wins else 1.0

    @property
    def avg_loss_pips(self) -> float:
        losses = [abs(r) for r in self.results if r < 0]
        return np.mean(losses) if losses else 1.0

    @property
    def sharpe(self) -> float:
        if len(self.results) < 2:
            return 0.0
        arr = np.array(self.results)
        return arr.mean() / (arr.std() + 1e-8) * np.sqrt(len(self.results))
