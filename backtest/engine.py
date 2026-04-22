"""
backtest/engine.py — Walk-forward backtesting with detailed analytics
Prevents look-ahead bias by training only on past data for each fold.
"""

import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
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
    fold_id:        int
    train_start:    pd.Timestamp
    train_end:      pd.Timestamp
    test_start:     pd.Timestamp
    test_end:       pd.Timestamp
    sharpe:         float
    max_drawdown:   float
    total_return:   float
    win_rate:       float
    n_trades:       int
    equity_curve:   List[float] = field(default_factory=list)


@dataclass
class BacktestReport:
    instrument:     str
    folds:          List[FoldResult]
    combined_equity: List[float] = field(default_factory=list)

    @property
    def mean_sharpe(self):   return np.mean([f.sharpe for f in self.folds])
    @property
    def mean_max_dd(self):   return np.mean([f.max_drawdown for f in self.folds])
    @property
    def mean_return(self):   return np.mean([f.total_return for f in self.folds])
    @property
    def mean_win_rate(self): return np.mean([f.win_rate for f in self.folds])


class WalkForwardEngine:
    """
    Walk-forward backtesting:
    - Splits data into N folds
    - Each fold: train on [0 .. fold_end], test on next window
    - Reports per-fold + aggregate metrics
    """

    def __init__(
        self,
        n_folds: int = 5,
        train_frac: float = 0.7,   # fraction of each fold used for training
        min_train_bars: int = 5000,
    ):
        self.n_folds       = n_folds
        self.train_frac    = train_frac
        self.min_train_bars = min_train_bars

    def run(
        self,
        df_1m: pd.DataFrame,
        df_5m: pd.DataFrame,
        instrument: str,
        total_timesteps_per_fold: int = 100_000,
    ) -> BacktestReport:
        """Run walk-forward validation across all folds."""
        logger.info(f"Walk-forward backtest: {instrument} | {self.n_folds} folds")

        total_bars = len(df_1m)
        fold_size  = total_bars // self.n_folds
        results    = []

        for fold_id in range(self.n_folds):
            fold_start = 0
            fold_end   = (fold_id + 1) * fold_size
            test_start = fold_end
            test_end   = min(fold_end + fold_size // 2, total_bars)

            if fold_end < self.min_train_bars or test_end <= test_start:
                logger.warning(f"Fold {fold_id}: insufficient data, skipping")
                continue

            # ── Split data ────────────────────────────────────────────────
            train_1m = df_1m.iloc[fold_start:fold_end]
            test_1m  = df_1m.iloc[test_start:test_end]
            train_5m = df_5m[df_5m.index <= train_1m.index[-1]]
            test_5m  = df_5m[
                (df_5m.index >= test_1m.index[0]) &
                (df_5m.index <= test_1m.index[-1])
            ]

            logger.info(
                f"Fold {fold_id}: train {len(train_1m):,} bars | test {len(test_1m):,} bars"
            )

            # ── Train ─────────────────────────────────────────────────────
            train_env = ForexTradingEnv(train_1m, train_5m, mode="train")
            model, vec_env = build_ppo_agent(train_env)
            cfg_override = PPO_CONFIG
            cfg_override.total_timesteps = total_timesteps_per_fold
            model = train_ppo(model, vec_env, cfg=cfg_override)

            # ── Test ──────────────────────────────────────────────────────
            test_env  = ForexTradingEnv(test_1m, test_5m, mode="eval")
            metrics   = self._run_test_episode(model, test_env)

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
                n_trades     = metrics["n_trades"],
                equity_curve = metrics["equity_curve"],
            )
            results.append(result)
            logger.info(
                f"  → Sharpe: {result.sharpe:.3f} | MaxDD: {result.max_drawdown:.2%} "
                f"| Return: {result.total_return:.2%} | WinRate: {result.win_rate:.2%}"
            )

        report = BacktestReport(
            instrument      = instrument,
            folds           = results,
            combined_equity = self._combine_equity(results),
        )
        self._print_summary(report)
        self._plot_equity(report)
        return report

    # ─────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────

    def _run_test_episode(self, model, env: ForexTradingEnv) -> dict:
        obs, _ = env.reset()
        done   = False
        pnl_list = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            pnl_list.append(info.get("net_pnl", 0.0))
            done = terminated or truncated

        arr     = np.array(pnl_list)
        std     = arr.std()
        sharpe  = float(arr.mean() / std * np.sqrt(252 * 1440)) if std > 0 else 0.0

        equity  = np.array(env.equity_curve)
        peak    = np.maximum.accumulate(equity)
        dd      = (equity - peak) / (peak + 1e-8)

        return {
            "sharpe":       sharpe,
            "max_dd":       float(dd.min()),
            "total_return": float((env.balance - ENV_CONFIG.initial_balance) / ENV_CONFIG.initial_balance),
            "win_rate":     float((arr > 0).mean()),
            "n_trades":     int((arr != 0).sum()),
            "equity_curve": equity.tolist(),
        }

    def _combine_equity(self, results: List[FoldResult]) -> List[float]:
        combined = []
        last_val = ENV_CONFIG.initial_balance
        for fold in results:
            if fold.equity_curve:
                scale = last_val / ENV_CONFIG.initial_balance
                scaled = [v * scale for v in fold.equity_curve]
                combined.extend(scaled)
                last_val = combined[-1]
        return combined

    def _print_summary(self, report: BacktestReport):
        print("\n" + "="*60)
        print(f"WALK-FORWARD BACKTEST SUMMARY — {report.instrument}")
        print("="*60)
        print(f"  Folds:          {len(report.folds)}")
        print(f"  Mean Sharpe:    {report.mean_sharpe:.3f}")
        print(f"  Mean MaxDD:     {report.mean_max_dd:.2%}")
        print(f"  Mean Return:    {report.mean_return:.2%}")
        print(f"  Mean Win Rate:  {report.mean_win_rate:.2%}")
        print("-"*60)
        for f in report.folds:
            print(f"  Fold {f.fold_id}: Sharpe={f.sharpe:.2f}  "
                  f"DD={f.max_drawdown:.2%}  Ret={f.total_return:.2%}  "
                  f"WR={f.win_rate:.2%}  Trades={f.n_trades}")
        print("="*60 + "\n")

    def _plot_equity(self, report: BacktestReport, save_path: str = "backtest_equity.png"):
        if not report.combined_equity:
            return
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))

        # Combined equity curve
        axes[0].plot(report.combined_equity, color="#2196F3", linewidth=1.5)
        axes[0].set_title(f"{report.instrument} — Combined Walk-Forward Equity")
        axes[0].set_ylabel("Account Value (USD)")
        axes[0].grid(alpha=0.3)
        axes[0].axhline(ENV_CONFIG.initial_balance, color="gray", linestyle="--", alpha=0.5)

        # Per-fold Sharpe bars
        fold_ids = [f.fold_id for f in report.folds]
        sharpes  = [f.sharpe for f in report.folds]
        colours  = ["#4CAF50" if s > 0 else "#F44336" for s in sharpes]
        axes[1].bar(fold_ids, sharpes, color=colours, alpha=0.8)
        axes[1].set_title("Sharpe Ratio per Fold")
        axes[1].set_xlabel("Fold")
        axes[1].set_ylabel("Sharpe Ratio")
        axes[1].axhline(0, color="black", linewidth=0.8)
        axes[1].grid(alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        logger.info(f"Equity chart saved → {save_path}")
        plt.close()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    print("Loading cached data...")
    df_1m = pd.read_parquet("data/cache/EURUSD_1m.parquet")
    df_5m = pd.read_parquet("data/cache/EURUSD_5m.parquet")

    print("Computing features...")
    df_1m = add_features(df_1m)
    df_5m = add_features(df_5m, prefix="m5")

    print(f"Total bars: {len(df_1m):,} (1m) | {len(df_5m):,} (5m)")

    engine = WalkForwardEngine(n_folds=5, min_train_bars=5000)
    report = engine.run(
        df_1m=df_1m,
        df_5m=df_5m,
        instrument="EURUSD",
        total_timesteps_per_fold=150_000,
    )