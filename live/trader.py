"""
live/trader.py — Live trading execution loop (MT5 edition)
"""

import time
import logging
import threading
import numpy as np
import pandas as pd
from collections import deque
from datetime import datetime, timezone
from typing import Optional

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from config import RISK_CONFIG, ENV_CONFIG
from data.mt5_feed import MT5Feed
from data.preprocessor import add_features, get_feature_columns
from risk.position_sizer import PositionSizer, RollingTradeStats

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

TRADING_SESSIONS = {"london": (7, 10), "overlap": (12, 16)}

def is_trading_time(utc_hour: int, utc_weekday: int) -> bool:
    if utc_weekday >= 5:
        return False
    for _, (start, end) in TRADING_SESSIONS.items():
        if start <= utc_hour < end:
            return True
    return False


class LiveTrader:
    def __init__(
        self,
        instrument: str = "EURUSD",
        model_path: str = "models/best/best_model",
        vec_norm_path: str = "models/vec_normalize.pkl",
    ):
        self.instrument = instrument.replace("_", "")
        self.feed = MT5Feed()

        self.model = PPO.load(model_path)
        try:
            self.vec_norm = VecNormalize.load(vec_norm_path, None)
            self.vec_norm.training = False
        except Exception:
            self.vec_norm = None

        acct = self.feed.get_account_summary()
        self.balance       = float(acct["balance"])
        self.peak_balance  = self.balance
        self.position      = 0.0
        self.open_ticket   = None
        self.entry_price   = None

        self.bars_1m = deque(maxlen=120)
        self.bars_5m = deque(maxlen=50)
        self._last_bar_min = None

        self.sizer       = PositionSizer()
        self.trade_stats = RollingTradeStats(window=50)
        self.daily_pnl   = 0.0
        self.halted      = False

        self._warmup()
        logger.info(f"LiveTrader ready | {self.instrument} | balance: {self.balance:.2f}")

    def run(self):
        logger.info("Starting live trading loop (Ctrl+C to stop)...")
        poll_thread = threading.Thread(
            target=self.feed.stream_prices,
            args=([self.instrument], self._on_tick, 0.5),
            daemon=True,
        )
        poll_thread.start()

        last_decision_bar = None
        while True:
            try:
                time.sleep(2)
                if self.halted:
                    time.sleep(30)
                    continue
                if len(self.bars_1m) < 2:
                    continue

                latest_bar_time = self.bars_1m[-1]["time"]
                if latest_bar_time == last_decision_bar:
                    continue
                last_decision_bar = latest_bar_time

                now = datetime.now(timezone.utc)
                if not is_trading_time(now.hour, now.weekday()):
                    self._close_any_position("outside session")
                    continue

                self._sync_account()
                self._check_circuit_breaker()
                self._decide()

            except KeyboardInterrupt:
                logger.info("Shutting down...")
                self._close_any_position("shutdown")
                self.feed.disconnect()
                break
            except Exception as e:
                logger.error(f"Main loop error: {e}", exc_info=True)
                time.sleep(10)

    def _on_tick(self, tick: dict):
        mid     = (tick["bid"] + tick["ask"]) / 2.0
        ts      = pd.Timestamp(tick["time"])
        bar_min = ts.floor("1min")

        if self._last_bar_min is None:
            self._last_bar_min = bar_min
            self._open_bar(bar_min, mid)
            return

        if bar_min == self._last_bar_min:
            b = self.bars_1m[-1]
            b["high"]   = max(b["high"], mid)
            b["low"]    = min(b["low"],  mid)
            b["close"]  = mid
            b["volume"] += 1
        else:
            self._update_5m_bar(self.bars_1m[-1])
            self._last_bar_min = bar_min
            self._open_bar(bar_min, mid)

    def _open_bar(self, bar_min, price):
        self.bars_1m.append({
            "time": bar_min, "open": price, "high": price,
            "low": price, "close": price, "volume": 1,
        })

    def _update_5m_bar(self, bar_1m):
        t5 = bar_1m["time"].floor("5min")
        if self.bars_5m and self.bars_5m[-1]["time"] == t5:
            b = self.bars_5m[-1]
            b["high"]   = max(b["high"], bar_1m["high"])
            b["low"]    = min(b["low"],  bar_1m["low"])
            b["close"]  = bar_1m["close"]
            b["volume"] += bar_1m["volume"]
        else:
            self.bars_5m.append({**bar_1m, "time": t5})

    def _decide(self):
        obs = self._build_obs()
        if obs is None:
            return

        if self.vec_norm is not None:
            obs = self.vec_norm.normalize_obs(obs.reshape(1, -1))[0]

        action, _ = self.model.predict(obs, deterministic=True)
        action_val = float(np.clip(action[0], -1.0, 1.0))

        current_price = self.bars_1m[-1]["close"]
        atr           = self._compute_atr()

        if abs(action_val) < 0.1:
            self._close_any_position("flat signal")
            return

        desired_dir = int(np.sign(action_val))
        current_dir = int(np.sign(self.position))

        if desired_dir == current_dir and abs(self.position) > 0:
            return

        if self.position != 0:
            self._close_any_position("direction change")
            time.sleep(1)

        sizing = self.sizer.compute(
            action_signal=action_val, balance=self.balance,
            current_price=current_price, atr=atr,
            win_rate=self.trade_stats.win_rate,
            avg_win=self.trade_stats.avg_win_pips,
            avg_loss=self.trade_stats.avg_loss_pips,
            instrument=self.instrument,
        )

        if abs(sizing.lots) < ENV_CONFIG.min_lots:
            return

        logger.info(f"SIGNAL {action_val:+.3f} → {sizing.lots:+.3f} lots | SL={sizing.sl_price:.5f} TP={sizing.tp_price:.5f}")

        resp = self.feed.market_order(
            instrument=self.instrument, units=sizing.lots,
            stop_loss_price=sizing.sl_price, take_profit_price=sizing.tp_price,
        )

        if "ticket" in resp:
            self.position    = sizing.lots
            self.entry_price = resp["price"]
            self.open_ticket = resp["ticket"]

    def _close_any_position(self, reason=""):
        if self.position == 0 or self.open_ticket is None:
            return
        try:
            resp = self.feed.close_position(self.open_ticket)
            if "profit" in resp:
                realised         = float(resp["profit"])
                self.daily_pnl  += realised
                self.balance    += realised
                self.peak_balance = max(self.peak_balance, self.balance)
                if self.entry_price:
                    pip_size = 0.01 if "JPY" in self.instrument else 0.0001
                    pnl_pips = (self.bars_1m[-1]["close"] - self.entry_price) / pip_size * np.sign(self.position)
                    self.trade_stats.record(pnl_pips)
                logger.info(f"CLOSED ({reason}) | PnL: {realised:+.2f} | Balance: {self.balance:.2f}")
        except Exception as e:
            logger.error(f"Close error: {e}")
        finally:
            self.position = 0.0; self.entry_price = None; self.open_ticket = None

    def _build_obs(self):
        if len(self.bars_1m) < 70 or len(self.bars_5m) < 25:
            return None
        df_1m = pd.DataFrame(list(self.bars_1m)).set_index("time")
        df_5m = pd.DataFrame(list(self.bars_5m)).set_index("time")
        try:
            df_1m = add_features(df_1m)
            df_5m = add_features(df_5m, prefix="m5")
        except Exception:
            return None

        feat_1m = [c for c in get_feature_columns()     if c in df_1m.columns]
        feat_5m = [c for c in get_feature_columns("m5") if c in df_5m.columns]
        w1 = df_1m[feat_1m].values[-60:]
        w5 = df_5m[feat_5m].values[-20:]
        if len(w1) < 60:
            w1 = np.vstack([np.zeros((60 - len(w1), w1.shape[1])), w1])
        if len(w5) < 20:
            w5 = np.vstack([np.zeros((20 - len(w5), w5.shape[1])), w5])

        initial = ENV_CONFIG.initial_balance
        acct = np.array([
            self.position / ENV_CONFIG.max_lots,
            (self.balance - initial) / initial,
            (self.balance - self.peak_balance) / initial,
            0.5, self.trade_stats.win_rate - 0.5,
            self.trade_stats.sharpe / 10.0,
        ], dtype=np.float32)

        return np.clip(np.concatenate([w1.flatten(), w5.flatten(), acct]).astype(np.float32), -10.0, 10.0)

    def _compute_atr(self, period=14):
        if len(self.bars_1m) < period + 1:
            return 0.0001
        df = pd.DataFrame(list(self.bars_1m)).tail(period + 1)
        tr = pd.concat([df["high"] - df["low"],
                        (df["high"] - df["close"].shift(1)).abs(),
                        (df["low"]  - df["close"].shift(1)).abs()], axis=1).max(axis=1)
        return float(tr.mean())

    def _sync_account(self):
        try:
            acct = self.feed.get_account_summary()
            self.balance = float(acct["balance"])
            self.peak_balance = max(self.peak_balance, self.balance)
            if self.open_ticket is not None:
                positions = self.feed.get_open_positions(self.instrument)
                if self.open_ticket not in [p.ticket for p in positions]:
                    logger.info("Position closed by SL/TP")
                    self.position = 0.0; self.entry_price = None; self.open_ticket = None
        except Exception as e:
            logger.debug(f"Sync error: {e}")

    def _check_circuit_breaker(self):
        dd = (self.balance - self.peak_balance) / (self.peak_balance + 1e-8)
        if dd < -RISK_CONFIG.max_daily_drawdown_pct:
            logger.warning(f"⚠️  CIRCUIT BREAKER: DD={dd:.2%}")
            self._close_any_position("circuit breaker")
            self.halted = True

    def _warmup(self):
        try:
            data = self.feed.get_training_data(self.instrument, n_bars=200)
            for ts, row in data["M1"].tail(120).iterrows():
                self.bars_1m.append({"time": ts, "open": row["open"], "high": row["high"],
                                     "low": row["low"], "close": row["close"], "volume": row["volume"]})
            for ts, row in data["M5"].tail(50).iterrows():
                self.bars_5m.append({"time": ts, "open": row["open"], "high": row["high"],
                                     "low": row["low"], "close": row["close"], "volume": row["volume"]})
            logger.info(f"Warmup done: {len(self.bars_1m)} 1m, {len(self.bars_5m)} 5m bars")
        except Exception as e:
            logger.warning(f"Warmup failed: {e}")
