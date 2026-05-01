"""
backtest/engine.py — Walk-forward backtesting
Trains fresh agents on expanding windows, tests on unseen future data.
No broker required — uses cached parquet data.

Usage:
    python backtest/engine.py --instrument EURUSD --folds 5
"""

import logging
import argparse
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

from config import ENV_CONFIG, PPO_CONFIG, MODEL_DIR
from data.preprocessor import add_features
from env.forex_env import ForexTradingEnv
from agents.ppo_agent import build_ppo_agent, train_ppo, evaluate_agent

logger = logging.getLogger(__name__)


@dataclass
class FoldResult:
    fold_id:      int
    train_start:  pd.Timestamp
    train_end:    pd.Timestamp
    test_start:   pd.Timestamp
    test_end:     pd.Timestamp
    sharpe:       float
    max_drawdown: float
    total_return: float
    win_rate:     float
    avg_pips:     float
    n_trades:     int
    equity_curve: List[float] = field(default_factory=list)


@dataclass
class BacktestReport:
    instrument:      str
    folds:           List[FoldResult]
    combined_equity: List[float] = field(default_factory=list)

    @property
    def mean_sharpe(self):   return np.mean([f.sharpe for f in self.folds])
    @property
    def mean_max_dd(self):   return np.mean([f.max_drawdown for f in self.folds])
    @property
    def mean_return(self):   return np.mean([f.total_return for f in self.folds])
    @property
    def mean_win_rate(self): return np.mean([f.win_rate for f in self.folds])
    @property
    def mean_avg_pips(self): return np.mean([f.avg_pips for f in self.folds])
    @property
    def pct_profitable_folds(self): return sum(1 for f in self.folds if f.sharpe > 0) / len(self.folds)


class WalkForwardEngine:
    """
    Walk-forward backtesting:
      - Splits data into N folds
      - Fold k: train on bars [0 .. k*fold_size], test on next half-fold
      - Each fold trains a fresh agent from scratch
      - Reports per-fold and aggregate metrics
    """

    def __init__(
        self,
        n_folds: int = 5,
        min_train_bars: int = 10_000,
    ):
        self.n_folds        = n_folds
        self.min_train_bars = min_train_bars

    def run(
        self,
        df_1m: pd.DataFrame,
        df_5m: pd.DataFrame,
        instrument: str,
        timesteps_per_fold: int = 300_000,
    ) -> BacktestReport:

        logger.info(f"Walk-forward backtest | {instrument} | {self.n_folds} folds | {len(df_1m):,} bars")

        total_bars = len(df_1m)
        fold_size  = total_bars // self.n_folds
        results    = []

        for fold_id in range(self.n_folds):
            train_end_idx = (fold_id + 1) * fold_size
            test_end_idx  = min(train_end_idx + fold_size // 2, total_bars)

            if train_end_idx < self.min_train_bars:
                logger.warning(f"Fold {fold_id}: only {train_end_idx} train bars, skipping")
                continue
            if test_end_idx <= train_end_idx:
                logger.warning(f"Fold {fold_id}: no test data, skipping")
                continue

            # Split
            train_1m = df_1m.iloc[:train_end_idx]
            test_1m  = df_1m.iloc[train_end_idx:test_end_idx]
            train_5m = df_5m[df_5m.index <= train_1m.index[-1]]
            test_5m  = df_5m[
                (df_5m.index >= test_1m.index[0]) &
                (df_5m.index <= test_1m.index[-1])
            ]

            if len(test_1m) < 500:
                logger.warning(f"Fold {fold_id}: test set too small ({len(test_1m)} bars), skipping")
                continue

            logger.info(
                f"Fold {fold_id}: train={len(train_1m):,} bars "
                f"({train_1m.index[0].date()}→{train_1m.index[-1].date()}) | "
                f"test={len(test_1m):,} bars "
                f"({test_1m.index[0].date()}→{test_1m.index[-1].date()})"
            )

            # Train fresh agent on this fold's data
            train_env = ForexTradingEnv(train_1m, train_5m, mode="train")
            model, vec_env = build_ppo_agent(train_env)

            cfg = PPO_CONFIG
            cfg.total_timesteps = timesteps_per_fold
            model = train_ppo(model, vec_env, cfg=cfg)

            # Test on unseen data
            test_env = ForexTradingEnv(test_1m, test_5m, mode="eval")
            metrics  = self._evaluate(model, test_env)

            result = FoldResult(
                fold_id      = fold_id,
                train_start  = train_1m.index[0],
                train_end    = train_1m.index[-1],
                test_start   = test_1m.index[0],
                test_end     = test_1m.index[-1],
                sharpe       = metrics["sharpe"],
                max_drawdown = metrics["max_dd"],
                total_return = metrics["total_return"],
                win_rate     = metrics["win_rate"],
                avg_pips     = metrics["avg_pips"],
                n_trades     = metrics["n_trades"],
                equity_curve = metrics["equity_curve"],
            )
            results.append(result)

            logger.info(
                f"  Fold {fold_id} result → "
                f"Sharpe={result.sharpe:.2f} | "
                f"Ret={result.total_return:.2%} | "
                f"MaxDD={result.max_drawdown:.2%} | "
                f"WR={result.win_rate:.2%} | "
                f"AvgPips={result.avg_pips:.4f} | "
                f"Trades={result.n_trades}"
            )

        if not results:
            raise RuntimeError("All folds were skipped — not enough data")

        report = BacktestReport(
            instrument      = instrument,
            folds           = results,
            combined_equity = self._combine_equity(results),
        )
        self._print_summary(report)
        self._plot_results(report)
        return report

    # ─────────────────────────────────────────
    # Evaluation
    # ─────────────────────────────────────────

    def _evaluate(self, model, env: ForexTradingEnv) -> dict:
        """Run one deterministic episode and collect metrics."""
        obs, _ = env.reset()
        done   = False
        pips   = []
        pnl    = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            pips.append(info.get("net_pips", 0.0))
            pnl.append(info.get("net_pnl", 0.0))
            done = terminated or truncated

        arr    = np.array(pips)
        std    = arr.std()
        sharpe = float(arr.mean() / std * np.sqrt(1440 * 252)) if std > 1e-8 else 0.0

        equity = np.array(env.equity_curve)
        peak   = np.maximum.accumulate(equity)
        dd     = (equity - peak) / (peak + 1e-8)

        return {
            "sharpe":       sharpe,
            "max_dd":       float(dd.min()),
            "total_return": float((env.balance - ENV_CONFIG.initial_balance) / ENV_CONFIG.initial_balance),
            "win_rate":     float((arr > 0).mean()),
            "avg_pips":     float(arr.mean()),
            "n_trades":     int((np.array(pnl) != 0).sum()),
            "equity_curve": equity.tolist(),
        }

    # ─────────────────────────────────────────
    # Reporting
    # ─────────────────────────────────────────

    def _combine_equity(self, results: List[FoldResult]) -> List[float]:
        combined = []
        scale    = 1.0
        for fold in results:
            if not fold.equity_curve:
                continue
            initial = ENV_CONFIG.initial_balance
            scaled  = [v / initial * initial * scale for v in fold.equity_curve]
            if combined:
                scale = combined[-1] / initial
                scaled = [v / initial * initial * scale for v in fold.equity_curve]
            combined.extend(scaled)
        return combined

    def _print_summary(self, report: BacktestReport):
        sep = "=" * 65
        print(f"\n{sep}")
        print(f"  WALK-FORWARD BACKTEST — {report.instrument}")
        print(sep)
        print(f"  Folds completed:     {len(report.folds)}")
        print(f"  Profitable folds:    {report.pct_profitable_folds:.0%}")
        print(f"  Mean Sharpe:         {report.mean_sharpe:.3f}")
        print(f"  Mean MaxDD:          {report.mean_max_dd:.2%}")
        print(f"  Mean Return:         {report.mean_return:.2%}")
        print(f"  Mean Win Rate:       {report.mean_win_rate:.2%}")
        print(f"  Mean AvgPips/step:   {report.mean_avg_pips:.4f}")
        print("-" * 65)
        print(f"  {'Fold':<6} {'Sharpe':>8} {'Return':>8} {'MaxDD':>8} {'WinRate':>9} {'AvgPips':>9} {'Trades':>7}")
        print("-" * 65)
        for f in report.folds:
            flag = "✓" if f.sharpe > 0 else "✗"
            print(
                f"  {flag} {f.fold_id:<4} "
                f"{f.sharpe:>8.2f} "
                f"{f.total_return:>8.2%} "
                f"{f.max_drawdown:>8.2%} "
                f"{f.win_rate:>9.2%} "
                f"{f.avg_pips:>9.4f} "
                f"{f.n_trades:>7}"
            )
        print(sep)

        # Verdict
        if report.mean_sharpe > 1.0 and report.pct_profitable_folds >= 0.6:
            print("  VERDICT: ✅ PASS — proceed to Step 2 (multi-pair expansion)")
        elif report.mean_sharpe > 0 and report.pct_profitable_folds >= 0.4:
            print("  VERDICT: ⚠️  MARGINAL — one more training run with more data")
        else:
            print("  VERDICT: ❌ FAIL — overfitting, needs architecture work")
        print(f"{sep}\n")

    def _plot_results(self, report: BacktestReport, save_path: str = "backtest_equity.png"):
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))

        if report.combined_equity:
            axes[0].plot(report.combined_equity, color="#2196F3", linewidth=1.2)
            axes[0].axhline(ENV_CONFIG.initial_balance, color="gray", linestyle="--", alpha=0.5)
            axes[0].set_title(f"{report.instrument} — Walk-Forward Combined Equity")
            axes[0].set_ylabel("Account Value (USD)")
            axes[0].grid(alpha=0.3)

        fold_ids = [f.fold_id for f in report.folds]
        sharpes  = [f.sharpe  for f in report.folds]
        colours  = ["#4CAF50" if s > 0 else "#F44336" for s in sharpes]
        axes[1].bar(fold_ids, sharpes, color=colours, alpha=0.8, width=0.6)
        axes[1].axhline(0, color="black", linewidth=0.8)
        axes[1].axhline(1, color="green", linewidth=0.8, linestyle="--", alpha=0.5, label="Target Sharpe=1")
        axes[1].set_title("Out-of-Sample Sharpe per Fold")
        axes[1].set_xlabel("Fold")
        axes[1].set_ylabel("Sharpe Ratio")
        axes[1].legend()
        axes[1].grid(alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        logger.info(f"Chart saved → {save_path}")
        plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Walk-forward backtest")
    parser.add_argument("--instrument",  default="EURUSD")
    parser.add_argument("--folds",       type=int, default=5)
    parser.add_argument("--timesteps",   type=int, default=300_000, help="Timesteps per fold")
    args = parser.parse_args()

    sym      = args.instrument.upper()
    cache_1m = f"data/cache/{sym}_1m.parquet"
    cache_5m = f"data/cache/{sym}_5m.parquet"

    if not os.path.exists(cache_1m):
        raise FileNotFoundError(
            f"No cached data found at {cache_1m}.\n"
            f"Run first: python data/downloader.py --source dukascopy --instruments {sym}"
        )

    print(f"Loading {sym} data...")
    df_1m = pd.read_parquet(cache_1m)
    df_5m = pd.read_parquet(cache_5m)

    print("Computing features...")
    df_1m = add_features(df_1m)
    df_5m = add_features(df_5m, prefix="m5")

    print(f"Total: {len(df_1m):,} 1m bars | {len(df_5m):,} 5m bars")

    engine = WalkForwardEngine(n_folds=args.folds, min_train_bars=5_000)
    report = engine.run(
        df_1m               = df_1m,
        df_5m               = df_5m,
        instrument          = sym,
        timesteps_per_fold  = args.timesteps,
    )
