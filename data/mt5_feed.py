"""
data/mt5_feed.py — MetaTrader 5 data feed & order execution
Replaces oanda_feed.py entirely. Everything else in the system is unchanged.
"""

import time
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Optional, Callable
import MetaTrader5 as mt5

from config import MT5_CONFIG

logger = logging.getLogger(__name__)


def require_mt5(fn):
    """Decorator: ensure MT5 is initialised before any call."""
    def wrapper(self, *args, **kwargs):
        if not self._connected:
            self.connect()
        return fn(self, *args, **kwargs)
    return wrapper


class MT5Feed:
    """
    MetaTrader 5 data feed and order execution.
    Drop-in replacement for OandaFeed.

    Supports:
      - Historical OHLCV bar downloads (any timeframe)
      - Live price polling (MT5 has no push stream — we poll every second)
      - Market orders with SL/TP
      - Position & account queries
    """

    # MT5 timeframe constants
    TF_MAP = {
        "M1":  mt5.TIMEFRAME_M1,
        "M5":  mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "H1":  mt5.TIMEFRAME_H1,
        "H4":  mt5.TIMEFRAME_H4,
        "D1":  mt5.TIMEFRAME_D1,
    }

    def __init__(self):
        self._connected = False
        self.connect()

    def connect(self):
        """Initialise MT5 terminal connection."""
        cfg = MT5_CONFIG

        if not mt5.initialize(
            path    = cfg.terminal_path or None,
            login   = cfg.login   or None,
            password= cfg.password or None,
            server  = cfg.server  or None,
        ):
            err = mt5.last_error()
            raise ConnectionError(
                f"MT5 initialisation failed: {err}\n"
                "Make sure MetaTrader 5 is installed and running."
            )

        info = mt5.account_info()
        self._connected = True
        logger.info(
            f"MT5 connected | Account: {info.login} | "
            f"Broker: {info.company} | Balance: {info.balance:.2f} {info.currency}"
        )

    def disconnect(self):
        mt5.shutdown()
        self._connected = False
        logger.info("MT5 disconnected")

    # ─────────────────────────────────────────
    # Historical Data
    # ─────────────────────────────────────────

    @require_mt5
    def get_candles(
        self,
        instrument: str,
        granularity: str,
        count: int = 500,
        from_dt: Optional[datetime] = None,
        to_dt: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV candles from MT5 terminal.
        instrument: e.g. "EURUSD" (no underscore for MT5)
        granularity: "M1", "M5", "H1", etc.
        """
        tf = self.TF_MAP.get(granularity, mt5.TIMEFRAME_M1)

        if from_dt and to_dt:
            rates = mt5.copy_rates_range(instrument, tf, from_dt, to_dt)
        else:
            rates = mt5.copy_rates_from_pos(instrument, tf, 0, count)

        if rates is None or len(rates) == 0:
            logger.warning(f"No data returned for {instrument} {granularity}")
            return pd.DataFrame()

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.set_index("time")
        df = df.rename(columns={
            "open": "open", "high": "high", "low": "low",
            "close": "close", "tick_volume": "volume"
        })
        return df[["open", "high", "low", "close", "volume"]]

    @require_mt5
    def get_training_data(self, instrument: str, n_bars: int = 50_000) -> dict:
        """Download 1m + 5m bars. Returns {"M1": df_1m, "M5": df_5m}"""
        sym = instrument.replace("_", "")
        logger.info(f"Downloading {n_bars} M1 bars for {sym}...")

        # Fetch M1 directly with count
        rates_1m = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M1, 0, n_bars)
        rates_5m = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, n_bars // 5)

        if rates_1m is None or len(rates_1m) == 0:
            raise ValueError(
                f"No M1 data returned for {sym}. "
                "Make sure the EURUSD chart is open in MT5 and has history loaded. "
                "Open a 1-minute EURUSD chart in MT5 and scroll back as far as possible, then retry."
            )

        df_1m = self._rates_to_df(rates_1m)
        df_5m = self._rates_to_df(rates_5m)

        logger.info(f"  1m bars: {len(df_1m)}  |  5m bars: {len(df_5m)}")
        return {"M1": df_1m, "M5": df_5m}
    # ─────────────────────────────────────────
    # Account Info
    # ─────────────────────────────────────────

    @require_mt5
    def get_account_summary(self) -> dict:
        info = mt5.account_info()
        return {
            "balance":  info.balance,
            "equity":   info.equity,
            "margin":   info.margin,
            "currency": info.currency,
            "leverage": info.leverage,
            "login":    info.login,
        }

    @require_mt5
    def get_open_positions(self, symbol: Optional[str] = None) -> list:
        """Return list of open positions, optionally filtered by symbol."""
        if symbol:
            positions = mt5.positions_get(symbol=symbol.replace("_", ""))
        else:
            positions = mt5.positions_get()
        return list(positions) if positions else []

    # ─────────────────────────────────────────
    # Order Management
    # ─────────────────────────────────────────

    @require_mt5
    def market_order(
        self,
        instrument: str,
        units: float,                          # positive = buy, negative = sell
        stop_loss_price: Optional[float] = None,
        take_profit_price: Optional[float] = None,
        comment: str = "DRL_Scalper",
    ) -> dict:
        """
        Place a market order.
        units: in lots (0.01 = micro lot). Positive = buy, negative = sell.
        """
        sym    = instrument.replace("_", "")
        lots   = abs(units)
        action = mt5.ORDER_TYPE_BUY if units > 0 else mt5.ORDER_TYPE_SELL

        # Get current price
        tick = mt5.symbol_info_tick(sym)
        price = tick.ask if units > 0 else tick.bid

        request = {
            "action":     mt5.TRADE_ACTION_DEAL,
            "symbol":     sym,
            "volume":     round(lots, 2),
            "type":       action,
            "price":      price,
            "deviation":  20,           # max price deviation (points)
            "magic":      20260101,     # magic number to identify our trades
            "comment":    comment,
            "type_time":  mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        if stop_loss_price:
            request["sl"] = round(stop_loss_price, 5)
        if take_profit_price:
            request["tp"] = round(take_profit_price, 5)

        result = mt5.order_send(request)

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            err_msg = f"Order failed: retcode={result.retcode} comment={result.comment}"
            logger.error(err_msg)
            return {"error": err_msg, "retcode": result.retcode}

        logger.info(
            f"Order filled | {'+' if units>0 else ''}{units:.2f} lots {sym} "
            f"@ {result.price:.5f} | ticket={result.order}"
        )
        return {
            "ticket":   result.order,
            "price":    result.price,
            "volume":   result.volume,
            "symbol":   sym,
        }

    @require_mt5
    def close_position(self, ticket: int) -> dict:
        """Close a specific position by ticket number."""
        position = None
        positions = mt5.positions_get()
        if positions:
            for p in positions:
                if p.ticket == ticket:
                    position = p
                    break

        if not position:
            logger.warning(f"Position {ticket} not found")
            return {"error": "position not found"}

        # Close by placing opposite order
        close_type = mt5.ORDER_TYPE_SELL if position.type == 0 else mt5.ORDER_TYPE_BUY
        tick  = mt5.symbol_info_tick(position.symbol)
        price = tick.bid if position.type == 0 else tick.ask

        request = {
            "action":     mt5.TRADE_ACTION_DEAL,
            "symbol":     position.symbol,
            "volume":     position.volume,
            "type":       close_type,
            "position":   ticket,
            "price":      price,
            "deviation":  20,
            "magic":      20260101,
            "comment":    "DRL_Close",
            "type_time":  mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Close failed: retcode={result.retcode}")
            return {"error": result.comment, "retcode": result.retcode}

        profit = position.profit
        logger.info(f"Position {ticket} closed | PnL: {profit:+.2f}")
        return {"ticket": result.order, "profit": profit}

    @require_mt5
    def close_all_positions(self, instrument: str):
        """Close all open positions for a symbol."""
        sym       = instrument.replace("_", "")
        positions = mt5.positions_get(symbol=sym)
        if not positions:
            return
        for p in positions:
            self.close_position(p.ticket)

    # ─────────────────────────────────────────
    # Live Price Polling
    # ─────────────────────────────────────────

    @require_mt5
    def stream_prices(self, instruments_list: list, callback: Callable, interval: float = 0.5):
        """
        Poll prices every `interval` seconds and call callback on each update.
        MT5 doesn't push ticks — we poll. 0.5s is fine for 1m scalping.
        callback signature: ({"instrument": str, "bid": float, "ask": float, "time": str})
        """
        syms = [s.replace("_", "") for s in instruments_list]
        logger.info(f"Starting price poll for {syms} every {interval}s...")

        while True:
            for sym in syms:
                tick = mt5.symbol_info_tick(sym)
                if tick:
                    callback({
                        "instrument": sym,
                        "bid":  tick.bid,
                        "ask":  tick.ask,
                        "time": pd.Timestamp(tick.time, unit="s", tz="UTC").isoformat(),
                    })
            time.sleep(interval)

    # ─────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────

    @require_mt5
    def get_symbol_info(self, instrument: str) -> dict:
        sym  = instrument.replace("_", "")
        info = mt5.symbol_info(sym)
        if not info:
            return {}
        return {
            "symbol":      info.name,
            "pip_size":    info.point * 10,   # 1 pip = 10 points for 5-digit brokers
            "point":       info.point,
            "lot_size":    info.trade_contract_size,
            "min_lot":     info.volume_min,
            "max_lot":     info.volume_max,
            "lot_step":    info.volume_step,
            "spread":      info.spread,
            "digits":      info.digits,
        }

    @require_mt5
    def get_current_price(self, instrument: str) -> dict:
        sym  = instrument.replace("_", "")
        tick = mt5.symbol_info_tick(sym)
        return {"bid": tick.bid, "ask": tick.ask, "mid": (tick.bid + tick.ask) / 2}

    def _rates_to_df(self, rates) -> pd.DataFrame:
        """Convert MT5 rates array to properly named DataFrame."""
        df = pd.DataFrame(rates)
        # MT5 returns columns: time, open, high, low, close, tick_volume, spread, real_volume
        df = df.rename(columns={
            "time":        "time",
            "open":        "open",
            "high":        "high",
            "low":         "low",
            "close":       "close",
            "tick_volume": "volume",
        })
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.set_index("time")
        return df[["open", "high", "low", "close", "volume"]]