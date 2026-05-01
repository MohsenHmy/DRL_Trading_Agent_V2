"""
data/downloader.py — Forex data downloader (no broker required)
Supports two sources:
  1. Dukascopy  — 6+ months of M1 data, free, no account needed
  2. yfinance   — 60 days of M1 data, easier but less history

Usage:
    python data/downloader.py --source dukascopy --instruments EURUSD GBPUSD --days 180
    python data/downloader.py --source yfinance   --instruments EURUSD GBPUSD
"""

import os
import time
import struct
import lzma
import logging
import argparse
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data/cache")

# ─────────────────────────────────────────────────────────────────────────────
# Dukascopy downloader
# ─────────────────────────────────────────────────────────────────────────────

# Price divisors: 5-digit brokers use 100000, JPY pairs use 1000
DIVISORS = {
    "USDJPY": 1000, "EURJPY": 1000, "GBPJPY": 1000,
    "AUDJPY": 1000, "CADJPY": 1000, "CHFJPY": 1000,
}

def _dukascopy_url(symbol: str, dt: datetime) -> str:
    """Build Dukascopy CDN URL — tries new format first."""
    # New format (2024+)
    return (
        f"https://datafeed.dukascopy.com/datafeed/{symbol}/"
        f"{dt.year}/{dt.month - 1:02d}/{dt.day:02d}/BID_candles_min_1.bi5"
    )

def _parse_bi5(data: bytes, day_start: datetime, divisor: int) -> List[dict]:
    """Parse Dukascopy bi5 binary — candle format."""
    if len(data) == 0:
        return []
    rows = []
    record_size = 24
    n = len(data) // record_size
    for i in range(n):
        chunk = data[i * record_size:(i + 1) * record_size]
        if len(chunk) < record_size:
            break
        # Candle format: timestamp(4), open(4), high(4), low(4), close(4), volume(4)
        ts_offset, o, h, l, c, vol = struct.unpack(">iiiiif", chunk)
        ts = day_start + timedelta(milliseconds=int(ts_offset))
        rows.append({
            "time":   ts,
            "open":   o / divisor,
            "high":   h / divisor,
            "low":    l / divisor,
            "close":  c / divisor,
            "volume": float(abs(vol)),
        })
    return rows


def download_dukascopy(
    symbol: str,
    start: datetime,
    end: datetime,
    retries: int = 3,
) -> pd.DataFrame:
    """
    Download M1 OHLCV data from Dukascopy for a date range.
    symbol: e.g. "EURUSD" (uppercase, no slash)
    """
    divisor = DIVISORS.get(symbol, 100_000)
    all_rows = []

    current = start.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=timezone.utc)
    end_utc = end.replace(tzinfo=timezone.utc) if end.tzinfo is None else end
    total_days = (end_utc - current).days

    logger.info(f"Downloading {symbol} from {start.date()} to {end.date()} ({total_days} days)...")

    day_count = 0
    while current < end_utc:
        # Skip weekends
        if current.weekday() < 5:
            url = _dukascopy_url(symbol, current)

            for attempt in range(retries):
                try:
                    resp = requests.get(url, timeout=15)
                    if resp.status_code == 200 and len(resp.content) > 10:
                        raw = lzma.decompress(resp.content)
                        rows = _parse_bi5(raw, current, divisor)
                        all_rows.extend(rows)
                    break
                except Exception:
                    if attempt < retries - 1:
                        time.sleep(1)

            time.sleep(0.05)  # gentle rate limiting

        current += timedelta(days=1)
        day_count += 1

        if day_count % 30 == 0:
            logger.info(f"  Progress: {current.date()} | Bars so far: {len(all_rows):,}")

    if not all_rows:
        raise ValueError(
            f"No data downloaded for {symbol}. "
            "Check your internet connection and try a different date range."
        )

    df = pd.DataFrame(all_rows)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time").sort_index()

    # Resample to clean 1-minute bars (tick data → 1m OHLCV)
    df_1m = df.resample("1min").agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }).dropna()

    logger.info(f"  {symbol}: {len(df_1m):,} 1m bars downloaded")
    return df_1m


# ─────────────────────────────────────────────────────────────────────────────
# yfinance downloader (fallback — 60 days max for M1)
# ─────────────────────────────────────────────────────────────────────────────

YFINANCE_TICKERS = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",
    "USDCHF": "USDCHF=X",
    "NZDUSD": "NZDUSD=X",
    "EURGBP": "EURGBP=X",
}

def download_yfinance(symbol: str, days: int = 59) -> pd.DataFrame:
    """
    Download M1 data from Yahoo Finance (max 60 days).
    Free, no account needed, but less history than Dukascopy.
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("Run: pip install yfinance")

    ticker = YFINANCE_TICKERS.get(symbol)
    if not ticker:
        raise ValueError(f"Unknown symbol {symbol}. Available: {list(YFINANCE_TICKERS.keys())}")

    logger.info(f"Downloading {symbol} ({ticker}) from Yahoo Finance (last {days} days)...")

    df = yf.download(
        ticker,
        period=f"{days}d",
        interval="1m",
        auto_adjust=True,
        progress=False,
    )

    if df.empty:
        raise ValueError(f"No data returned for {symbol} from Yahoo Finance")

    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [c.lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.dropna()

    logger.info(f"  {symbol}: {len(df):,} 1m bars (Yahoo Finance)")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Main download + cache function
# ─────────────────────────────────────────────────────────────────────────────

def download_and_cache(
    instruments: List[str],
    source: str = "dukascopy",
    days: int = 180,
    force_refresh: bool = False,
) -> dict:
    """
    Download data for multiple instruments and cache as parquet.
    Returns dict of {symbol: {"M1": df_1m, "M5": df_5m}}
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    end   = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    for symbol in instruments:
        cache_1m = CACHE_DIR / f"{symbol}_1m.parquet"
        cache_5m = CACHE_DIR / f"{symbol}_5m.parquet"

        # Use cache if available and not forcing refresh
        if not force_refresh and cache_1m.exists() and cache_5m.exists():
            logger.info(f"{symbol}: loading from cache...")
            df_1m = pd.read_parquet(cache_1m)
            df_5m = pd.read_parquet(cache_5m)
            logger.info(f"  {symbol}: {len(df_1m):,} 1m bars (cached)")
            results[symbol] = {"M1": df_1m, "M5": df_5m}
            continue

        # Download fresh data
        try:
            if source == "dukascopy":
                df_1m = download_dukascopy(symbol, start, end)
            elif source == "yfinance":
                df_1m = download_yfinance(symbol, days=min(days, 59))
            else:
                raise ValueError(f"Unknown source: {source}. Use 'dukascopy' or 'yfinance'")

            # Derive 5m from 1m
            df_5m = df_1m.resample("5min").agg({
                "open":   "first",
                "high":   "max",
                "low":    "min",
                "close":  "last",
                "volume": "sum",
            }).dropna()

            # Cache to disk
            df_1m.to_parquet(cache_1m)
            df_5m.to_parquet(cache_5m)

            logger.info(
                f"  ✓ {symbol}: {len(df_1m):,} 1m | {len(df_5m):,} 5m | "
                f"from {df_1m.index[0].date()} to {df_1m.index[-1].date()}"
            )
            results[symbol] = {"M1": df_1m, "M5": df_5m}

        except Exception as e:
            logger.error(f"  ✗ {symbol} failed: {e}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Download forex M1 data")
    parser.add_argument("--source",      default="dukascopy", choices=["dukascopy", "yfinance"])
    parser.add_argument("--instruments", nargs="+", default=["EURUSD", "GBPUSD", "USDJPY", "AUDUSD"])
    parser.add_argument("--days",        type=int, default=180, help="Days of history to download")
    parser.add_argument("--refresh",     action="store_true",   help="Force re-download even if cached")
    args = parser.parse_args()

    print(f"\nSource:      {args.source}")
    print(f"Instruments: {args.instruments}")
    print(f"Days:        {args.days}")
    print(f"Cache dir:   {CACHE_DIR.absolute()}\n")

    results = download_and_cache(
        instruments   = args.instruments,
        source        = args.source,
        days          = args.days,
        force_refresh = args.refresh,
    )

    print("\n" + "="*50)
    print("DOWNLOAD SUMMARY")
    print("="*50)
    for sym, data in results.items():
        df = data["M1"]
        print(f"  {sym}: {len(df):,} bars | {df.index[0].date()} → {df.index[-1].date()}")
    print("="*50)
    print("\nReady to train:")
    print("  python train.py --instrument EURUSD --timesteps 2000000 --from_cache")
