"""
TLC Pro Phase 1 backtester.

Trade rules (exact)
-------------------
1. Signal source: engine `entry_signal` = first retest confirmation after a
   filtered bull/bear breakout (Pine WAIT_FOR_RETEST → READY via in_zone).
2. Direction: +1 long / -1 short from the armed setup.
3. Entry price: closing price of the retest confirmation bar.
4. Initial risk levels: stop / T1 / T2 computed on the breakout bar
   (Pine active_stop / active_t1 / active_t2) and carried on the signal row.
5. Initial risk R = |entry - stop|. If R <= 0, skip the trade.
6. Partials:
   - Scale out 50% at T1.
   - Move stop to breakeven (entry) after T1 fill.
   - Remainder 50% runs to T2 or stop.
7. Same-bar stop/target ambiguity: STOP FIRST (conservative).
   Evaluation order on each bar after entry:
   a) Stop hit? → close remaining size at stop.
   b) Else if T1 still pending and T1 hit? → take 50%, arm BE stop.
   c) Else if T2 hit? → close remaining at T2.
8. One open position per ticker; ignore new entries while flat is false.
9. Open trades marked-to-market at the last bar close on series end.
10. No fees/slippage in the base run (reported in R-multiples of initial risk).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tlc.config import EngineConfig
from tlc.data import DEFAULT_TICKERS, load_csv, load_tickers
from tlc.engine import TLCEngine


@dataclass
class Trade:
    ticker: str
    direction: int
    entry_time: pd.Timestamp
    entry_price: float
    stop: float
    t1: float
    t2: float
    risk: float
    exit_time: pd.Timestamp | None = None
    exit_price: float | None = None
    pnl_r: float = 0.0
    pnl_price: float = 0.0
    outcome: str = "open"
    hit_t1: bool = False
    hit_t2: bool = False
    hit_stop: bool = False
    bars_held: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("entry_time", "exit_time"):
            if d[k] is not None:
                d[k] = str(d[k])
        return d


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    equity_r: pd.Series | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    ticker: str = ""

    @property
    def trades_df(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame()
        return pd.DataFrame([t.to_dict() for t in self.trades])


def _hit_stop(direction: int, low: float, high: float, stop: float) -> bool:
    if direction > 0:
        return low <= stop
    return high >= stop


def _hit_target(direction: int, low: float, high: float, target: float) -> bool:
    if direction > 0:
        return high >= target
    return low <= target


def simulate_ticker(
    ohlcv: pd.DataFrame,
    ticker: str,
    config: EngineConfig | None = None,
) -> BacktestResult:
    cfg = config or EngineConfig()
    engine = TLCEngine(cfg)
    result = engine.run(ohlcv, ticker=ticker)
    bars = result.bars
    signals = result.signals

    trades: list[Trade] = []
    position: Trade | None = None
    size_remaining = 0.0
    stop_price = np.nan
    t1_pending = True
    equity_points: list[tuple[pd.Timestamp, float]] = []
    realized_r = 0.0

    index = bars.index
    for i, ts in enumerate(index):
        row = bars.iloc[i]
        sig = signals.iloc[i]

        # Manage open position on this bar (entry bar: skip management —
        # fills assumed at close, so stop/targets apply from next bar).
        if position is not None and ts > position.entry_time:
            high = float(row["high"])
            low = float(row["low"])
            direction = position.direction
            bar_pnl_r = 0.0

            stop_hit = _hit_stop(direction, low, high, stop_price)
            t1_hit = t1_pending and _hit_target(direction, low, high, position.t1)
            t2_hit = _hit_target(direction, low, high, position.t2)

            # Conservative: stop first
            if stop_hit:
                exit_px = stop_price
                piece = size_remaining
                move = direction * (exit_px - position.entry_price)
                bar_pnl_r = (move / position.risk) * piece
                position.pnl_r += bar_pnl_r
                position.pnl_price += move * piece
                position.hit_stop = True
                position.exit_time = ts
                position.exit_price = exit_px
                position.bars_held = i - index.get_loc(position.entry_time)
                if position.hit_t1:
                    position.outcome = "be_stop" if abs(exit_px - position.entry_price) < 1e-9 else "stop_after_t1"
                else:
                    position.outcome = "stop"
                realized_r += bar_pnl_r
                size_remaining = 0.0
                trades.append(position)
                position = None
            else:
                if t1_hit:
                    # 50% off at T1
                    piece = 0.5
                    move = direction * (position.t1 - position.entry_price)
                    bar_pnl_r += (move / position.risk) * piece
                    position.pnl_r += (move / position.risk) * piece
                    position.pnl_price += move * piece
                    position.hit_t1 = True
                    t1_pending = False
                    size_remaining = 0.5
                    stop_price = position.entry_price  # breakeven
                    realized_r += (move / position.risk) * piece

                if size_remaining > 0 and t2_hit:
                    piece = size_remaining
                    move = direction * (position.t2 - position.entry_price)
                    add = (move / position.risk) * piece
                    bar_pnl_r += add
                    position.pnl_r += add
                    position.pnl_price += move * piece
                    position.hit_t2 = True
                    position.exit_time = ts
                    position.exit_price = position.t2
                    position.bars_held = i - index.get_loc(position.entry_time)
                    position.outcome = "t2" if position.hit_t1 else "t2_full"
                    realized_r += add
                    size_remaining = 0.0
                    trades.append(position)
                    position = None

        # New entry only when flat
        if position is None and bool(sig["entry_signal"]):
            stop = float(sig["stop"])
            t1 = float(sig["t1"])
            t2 = float(sig["t2"])
            entry = float(row["close"])
            direction = int(sig["entry_dir"])
            if direction == 0 or np.isnan(stop) or np.isnan(t1) or np.isnan(t2):
                pass
            else:
                risk = abs(entry - stop)
                if risk > 1e-12:
                    position = Trade(
                        ticker=ticker,
                        direction=direction,
                        entry_time=ts,
                        entry_price=entry,
                        stop=stop,
                        t1=t1,
                        t2=t2,
                        risk=risk,
                    )
                    size_remaining = 1.0
                    stop_price = stop
                    t1_pending = True

        equity_points.append((ts, realized_r + _open_mtm_r(position, size_remaining, float(row["close"]))))

    # Close any leftover at last close
    if position is not None:
        last_ts = index[-1]
        last_close = float(bars.iloc[-1]["close"])
        move = position.direction * (last_close - position.entry_price)
        add = (move / position.risk) * size_remaining
        position.pnl_r += add
        position.pnl_price += move * size_remaining
        position.exit_time = last_ts
        position.exit_price = last_close
        position.outcome = "eod"
        position.bars_held = len(index) - 1 - index.get_loc(position.entry_time)
        realized_r += add
        trades.append(position)
        equity_points[-1] = (last_ts, realized_r)

    equity = pd.Series(
        [v for _, v in equity_points],
        index=pd.DatetimeIndex([t for t, _ in equity_points]),
        name="equity_r",
    )
    metrics = compute_metrics(trades, equity, ticker=ticker)
    return BacktestResult(trades=trades, equity_r=equity, metrics=metrics, ticker=ticker)


def _open_mtm_r(position: Trade | None, size: float, price: float) -> float:
    """Unrealized R on the still-open fraction (partials already in realized_r)."""
    if position is None or size <= 0:
        return 0.0
    move = position.direction * (price - position.entry_price)
    return (move / position.risk) * size


def compute_metrics(
    trades: list[Trade],
    equity: pd.Series | None = None,
    ticker: str = "",
) -> dict[str, Any]:
    if not trades:
        return {
            "ticker": ticker,
            "trades": 0,
            "win_rate": np.nan,
            "avg_r": np.nan,
            "expectancy_r": np.nan,
            "profit_factor": np.nan,
            "max_dd_r": np.nan,
            "long_trades": 0,
            "short_trades": 0,
            "long_avg_r": np.nan,
            "short_avg_r": np.nan,
            "total_r": 0.0,
        }

    rs = np.array([t.pnl_r for t in trades], dtype=float)
    wins = rs[rs > 0]
    losses = rs[rs < 0]
    longs = [t for t in trades if t.direction > 0]
    shorts = [t for t in trades if t.direction < 0]
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(-losses.sum()) if len(losses) else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else (np.inf if gross_win > 0 else np.nan)

    if equity is not None and len(equity):
        peak = equity.cummax()
        dd = equity - peak
        max_dd = float(dd.min())
    else:
        curve = np.cumsum(rs)
        peak = np.maximum.accumulate(curve)
        max_dd = float((curve - peak).min()) if len(curve) else 0.0

    return {
        "ticker": ticker,
        "trades": len(trades),
        "win_rate": float((rs > 0).mean()),
        "avg_r": float(rs.mean()),
        "expectancy_r": float(rs.mean()),
        "profit_factor": float(pf) if np.isfinite(pf) else None,
        "max_dd_r": max_dd,
        "long_trades": len(longs),
        "short_trades": len(shorts),
        "long_avg_r": float(np.mean([t.pnl_r for t in longs])) if longs else np.nan,
        "short_avg_r": float(np.mean([t.pnl_r for t in shorts])) if shorts else np.nan,
        "total_r": float(rs.sum()),
        "t1_hits": int(sum(t.hit_t1 for t in trades)),
        "t2_hits": int(sum(t.hit_t2 for t in trades)),
        "stops": int(sum(t.hit_stop for t in trades)),
    }


def run_backtest(
    data: dict[str, pd.DataFrame],
    config: EngineConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, dict[str, BacktestResult]]:
    cfg = config or EngineConfig()
    per: dict[str, BacktestResult] = {}
    for ticker, df in data.items():
        per[ticker] = simulate_ticker(df, ticker, cfg)

    metrics_rows = [r.metrics for r in per.values()]
    metrics_df = pd.DataFrame(metrics_rows)
    trade_frames = [r.trades_df for r in per.values() if not r.trades_df.empty]
    trades_df = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()

    # Combined equity: sum per-ticker R equity aligned on union of timestamps
    eq_parts = []
    for r in per.values():
        if r.equity_r is not None and len(r.equity_r):
            s = r.equity_r.copy()
            s.name = r.ticker
            eq_parts.append(s)
    if eq_parts:
        eq = pd.concat(eq_parts, axis=1).sort_index().ffill().fillna(0.0)
        combined_equity = eq.sum(axis=1)
        combined_equity.name = "equity_r"
    else:
        combined_equity = pd.Series(dtype=float, name="equity_r")

    overall_trades = []
    for r in per.values():
        overall_trades.extend(r.trades)
    overall = compute_metrics(overall_trades, combined_equity, ticker="ALL")
    return metrics_df, trades_df, combined_equity, per | {"__overall__": BacktestResult(trades=overall_trades, equity_r=combined_equity, metrics=overall, ticker="ALL")}


def ablation_study(
    data: dict[str, pd.DataFrame],
    base: EngineConfig | None = None,
) -> pd.DataFrame:
    """Turn each options filter off one at a time and compare overall metrics."""
    base = base or EngineConfig()
    scenarios: list[tuple[str, EngineConfig]] = [("baseline", base)]

    off_atr = EngineConfig.from_dict({**base.to_dict(), "use_atr_expansion": False})
    scenarios.append(("no_atr_expansion", off_atr))

    off_tod = EngineConfig.from_dict({**base.to_dict(), "use_tod_filter": False})
    scenarios.append(("no_tod_filter", off_tod))

    off_tgt = EngineConfig.from_dict({**base.to_dict(), "use_min_target": False})
    scenarios.append(("no_min_target", off_tgt))

    off_mtf = EngineConfig.from_dict({**base.to_dict(), "use_mtf": False})
    scenarios.append(("no_mtf", off_mtf))

    strict = EngineConfig.from_dict({**base.to_dict(), "options_mtf_boost": True})
    scenarios.append(("stricter_mtf_0.75", strict))

    rows = []
    for name, cfg in scenarios:
        _, trades_df, equity, bundle = run_backtest(data, cfg)
        m = bundle["__overall__"].metrics
        rows.append(
            {
                "scenario": name,
                **{k: v for k, v in m.items() if k != "ticker"},
            }
        )
    return pd.DataFrame(rows)


def plot_equity(equity: pd.Series, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=140)
    if equity is not None and len(equity):
        ax.plot(equity.index, equity.values, color="#0f6e56", lw=1.6)
        ax.fill_between(equity.index, equity.values, 0, alpha=0.12, color="#0f6e56")
    ax.set_title("TLC Pro Phase 1 — Combined Equity (R)")
    ax.set_ylabel("Cumulative R")
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_reports(
    metrics_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    equity: pd.Series,
    ablation_df: pd.DataFrame,
    overall: dict[str, Any],
    out_dir: Path,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    p_metrics = out_dir / "metrics_by_ticker.csv"
    metrics_df.to_csv(p_metrics, index=False)
    paths["metrics"] = p_metrics

    p_trades = out_dir / "trades.csv"
    trades_df.to_csv(p_trades, index=False)
    paths["trades"] = p_trades

    p_ablation = out_dir / "filter_ablation.csv"
    ablation_df.to_csv(p_ablation, index=False)
    paths["ablation"] = p_ablation

    p_equity_csv = out_dir / "equity_curve.csv"
    equity.to_csv(p_equity_csv, header=True)
    paths["equity_csv"] = p_equity_csv

    p_png = out_dir / "equity_curve.png"
    plot_equity(equity, p_png)
    paths["equity_png"] = p_png

    p_summary = out_dir / "summary.md"
    p_summary.write_text(_format_summary_md(overall, metrics_df, ablation_df), encoding="utf-8")
    paths["summary"] = p_summary

    p_json = out_dir / "overall.json"
    p_json.write_text(json.dumps(overall, indent=2, default=str), encoding="utf-8")
    paths["overall_json"] = p_json
    return paths


def _format_summary_md(
    overall: dict[str, Any],
    metrics_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
) -> str:
    lines = [
        "# TLC Pro Phase 1 — Backtest Summary",
        "",
        "## Trade rules",
        "",
        "- Entry on **retest confirmation** after a filtered breakout (not raw B-BO/S-BO).",
        "- Stop 1.5 ATR / T1 2.0 ATR / T2 3.5 ATR from breakout bar (Pine levels).",
        "- **50% off at T1**, stop → breakeven, remainder to T2 or stop.",
        "- Same-bar ambiguity: **stop first**.",
        "- One position per ticker; no fees/slippage; results in **R-multiples**.",
        "",
        "## Overall",
        "",
        f"- Trades: **{overall.get('trades')}**",
        f"- Win rate: **{_pct(overall.get('win_rate'))}**",
        f"- Avg R / expectancy: **{_num(overall.get('avg_r'))}**",
        f"- Profit factor: **{_num(overall.get('profit_factor'))}**",
        f"- Max drawdown (R): **{_num(overall.get('max_dd_r'))}**",
        f"- Long / short: **{overall.get('long_trades')}** / **{overall.get('short_trades')}**",
        f"- Total R: **{_num(overall.get('total_r'))}**",
        "",
        "## Per ticker",
        "",
        _df_table(metrics_df),
        "",
        "## Options filter ablation",
        "",
        _df_table(ablation_df) if ablation_df is not None and len(ablation_df) else "_skipped_",
        "",
        "## Caveats",
        "",
        "- yfinance 5m history is capped near ~60 days — small sample.",
        "- Resampled MTF EMAs approximate `request.security` (no lookahead via HTF shift).",
        "- Indicator warm-up and Yahoo gaps can differ from TradingView feeds.",
        "- No costs; intraday OHLC pathing is incomplete — stop-first is conservative.",
        "- Filter ablation on a short window risks overfitting noise.",
        "",
    ]
    return "\n".join(lines)


def _df_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_none_"
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


def _pct(x: Any) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{100 * float(x):.1f}%"


def _num(x: Any) -> str:
    if x is None:
        return "n/a"
    try:
        if isinstance(x, float) and not np.isfinite(x):
            return "inf" if x > 0 else str(x)
        if isinstance(x, float) and np.isnan(x):
            return "n/a"
        return f"{float(x):.3f}"
    except Exception:
        return str(x)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TLC Pro Phase 1 backtest")
    parser.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS))
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--lookback-days", type=int, default=59)
    parser.add_argument("--csv", nargs="*", default=None, help="Optional OHLCV CSV paths (ticker=stem)")
    parser.add_argument("--out", default="reports")
    parser.add_argument("--no-ablation", action="store_true")
    parser.add_argument("--stricter-mtf", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)

    data: dict[str, pd.DataFrame] = {}
    if args.csv:
        for p in args.csv:
            path = Path(p)
            data[path.stem.split("_")[0].upper()] = load_csv(path)
    else:
        data = load_tickers(
            args.tickers,
            interval=args.interval,
            lookback_days=args.lookback_days,
            prefer_cache=not args.no_cache,
        )

    cfg = EngineConfig(options_mtf_boost=args.stricter_mtf)
    metrics_df, trades_df, equity, bundle = run_backtest(data, cfg)
    overall = bundle["__overall__"].metrics

    if args.no_ablation:
        ablation_df = pd.DataFrame()
    else:
        ablation_df = ablation_study(data, cfg)

    paths = write_reports(
        metrics_df,
        trades_df,
        equity,
        ablation_df,
        overall,
        Path(args.out),
    )

    print("=== TLC Pro Phase 1 Backtest ===")
    print(f"Tickers: {', '.join(data.keys())}")
    print(f"Trades: {overall.get('trades')} | Win rate: {_pct(overall.get('win_rate'))} | "
          f"Avg R: {_num(overall.get('avg_r'))} | PF: {_num(overall.get('profit_factor'))} | "
          f"Max DD R: {_num(overall.get('max_dd_r'))}")
    print(f"Long/Short: {overall.get('long_trades')}/{overall.get('short_trades')} | Total R: {_num(overall.get('total_r'))}")
    for label, path in paths.items():
        print(f"  {label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
