"""
Flexible research simulator for TLC Pro.

Production defaults are unchanged: baseline SimParams matches the live
backtester rules, with optional costs and exit/entry variants for research.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable

import numpy as np
import pandas as pd

from tlc.backtest import Trade, BacktestResult, compute_metrics, _hit_stop, _hit_target, _open_mtm_r
from tlc.config import EngineConfig
from tlc.engine import TLCEngine


@dataclass
class SimParams:
    """Research knobs. Defaults mirror production backtest + zero cost."""

    name: str = "baseline"
    engine: EngineConfig = field(default_factory=EngineConfig)

    # Costs: applied adversely on each fill (entry + every exit)
    slip_per_share: float = 0.0
    slip_bps: float = 0.0  # additional bps of price each side

    # Exit geometry (override engine risk fields when rebuilding levels)
    stop_atr: float | None = None
    t1_atr: float | None = None
    t2_atr: float | None = None
    levels_from: str = "breakout"  # "breakout" | "retest"
    partial_pct: float = 0.50  # fraction off at T1; 1.0 = full exit at T1
    trail_after_t1: str | None = None  # None | "atr" | "ema20"
    trail_atr_mult: float = 1.0
    time_stop_bars: int | None = None
    time_stop_hhmm: int | None = None  # e.g. 1545 America/New_York

    # Post-signal entry filters
    require_vwap_side: bool = False
    rsi_long_min: float | None = None  # require RSI >= for longs
    rsi_short_max: float | None = None  # require RSI <= for shorts
    require_ema50_slope: bool = False
    long_only: bool = False
    skip_midday: bool = False  # skip 11:30–14:00 NY entries
    shorts_mtf_min: float | None = None  # if set, shorts need |align| >= this
    # Re-entry cap (default off): max entries per ticker per side (long/short) per NY session day
    max_entries_per_side_day: int | None = None
    # Alternative cap (default off): max full STOP-OUTS (stop hit before T1) per ticker per side per day
    max_stops_per_side_day: int | None = None

    def stop_mult(self) -> float:
        return self.engine.stop_atr if self.stop_atr is None else self.stop_atr

    def t1_mult(self) -> float:
        return self.engine.t1_atr if self.t1_atr is None else self.t1_atr

    def t2_mult(self) -> float:
        return self.engine.t2_atr if self.t2_atr is None else self.t2_atr

    def with_updates(self, **kwargs: Any) -> "SimParams":
        eng = kwargs.pop("engine", None)
        base = replace(self, **kwargs)
        if eng is not None:
            base.engine = eng
        return base


def _slip_dollars(price: float, params: SimParams) -> float:
    return float(params.slip_per_share) + float(params.slip_bps) * 1e-4 * price


def _ny_hhmm(ts: pd.Timestamp) -> int:
    ny = ts.tz_convert("America/New_York")
    return int(ny.hour * 100 + ny.minute)


def _session_bucket(ts: pd.Timestamp) -> str:
    m = _ny_hhmm(ts)
    if 945 <= m < 1130:
        return "morning"
    if 1130 <= m < 1400:
        return "midday"
    if 1400 <= m < 1545:
        return "afternoon"
    return "other"


def _passes_entry_filters(
    direction: int,
    row: pd.Series,
    sig: pd.Series,
    params: SimParams,
    ts: pd.Timestamp,
) -> bool:
    if params.long_only and direction < 0:
        return False
    if params.skip_midday and _session_bucket(ts) == "midday":
        return False
    if params.require_vwap_side:
        vwap = row.get("vwap", np.nan)
        close = float(row["close"])
        if np.isnan(vwap):
            return False
        if direction > 0 and close < float(vwap):
            return False
        if direction < 0 and close > float(vwap):
            return False
    rsi = row.get("rsi", np.nan)
    if direction > 0 and params.rsi_long_min is not None:
        if np.isnan(rsi) or float(rsi) < params.rsi_long_min:
            return False
    if direction < 0 and params.rsi_short_max is not None:
        if np.isnan(rsi) or float(rsi) > params.rsi_short_max:
            return False
    if params.require_ema50_slope:
        ema50 = row.get("ema50", np.nan)
        # slope via previous bar stored as ema50_prev if present
        ema50_prev = row.get("ema50_prev", np.nan)
        if np.isnan(ema50) or np.isnan(ema50_prev):
            return False
        if direction > 0 and not (float(ema50) > float(ema50_prev)):
            return False
        if direction < 0 and not (float(ema50) < float(ema50_prev)):
            return False
    if direction < 0 and params.shorts_mtf_min is not None:
        align = sig.get("align_score", np.nan)
        if np.isnan(align) or float(align) > -params.shorts_mtf_min:
            return False
    return True


def _rebuild_levels(
    direction: int,
    entry: float,
    atr: float,
    params: SimParams,
) -> tuple[float, float, float]:
    stop_m, t1_m, t2_m = params.stop_mult(), params.t1_mult(), params.t2_mult()
    if direction > 0:
        stop = entry - stop_m * atr
        t1 = entry + t1_m * atr
        t2 = entry + t2_m * atr
    else:
        stop = entry + stop_m * atr
        t1 = entry - t1_m * atr
        t2 = entry - t2_m * atr
    return stop, t1, t2


_ENGINE_CACHE: dict[tuple, tuple[pd.DataFrame, pd.DataFrame]] = {}


def _engine_key(cfg: EngineConfig, ticker: str, n: int) -> tuple:
    return (ticker, n, tuple(sorted(cfg.to_dict().items())))


def run_engine_cached(ohlcv: pd.DataFrame, ticker: str, cfg: EngineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = _engine_key(cfg, ticker, len(ohlcv))
    if key not in _ENGINE_CACHE:
        res = TLCEngine(cfg).run(ohlcv, ticker=ticker)
        bars = res.bars.copy()
        bars["ema50_prev"] = bars["ema50"].shift(1)
        _ENGINE_CACHE[key] = (bars, res.signals)
    return _ENGINE_CACHE[key]


def clear_engine_cache() -> None:
    _ENGINE_CACHE.clear()


def simulate(
    ohlcv: pd.DataFrame,
    ticker: str,
    params: SimParams | None = None,
) -> BacktestResult:
    params = params or SimParams()
    bars, signals = run_engine_cached(ohlcv, ticker, params.engine)

    trades: list[Trade] = []
    position: Trade | None = None
    size_remaining = 0.0
    stop_price = np.nan
    t1_pending = True
    entry_i = -1
    realized_r = 0.0
    entries_count: dict[tuple, int] = {}
    stops_count: dict[tuple, int] = {}
    equity_points: list[tuple[pd.Timestamp, float]] = []

    index = bars.index
    partial = float(params.partial_pct)
    partial = min(max(partial, 0.0), 1.0)

    for i, ts in enumerate(index):
        row = bars.iloc[i]
        sig = signals.iloc[i]
        high = float(row["high"])
        low = float(row["low"])
        close = float(row["close"])
        atr_i = float(row["atr"]) if not np.isnan(row["atr"]) else np.nan

        if position is not None and ts > position.entry_time:
            direction = position.direction
            bars_held = i - entry_i

            # Trail update before hit checks (stop can only tighten)
            if (not t1_pending) and params.trail_after_t1 and not np.isnan(atr_i):
                if params.trail_after_t1 == "atr":
                    if direction > 0:
                        trail = close - params.trail_atr_mult * atr_i
                        stop_price = max(stop_price, trail)
                    else:
                        trail = close + params.trail_atr_mult * atr_i
                        stop_price = min(stop_price, trail)
                elif params.trail_after_t1 == "ema20":
                    ema20 = float(row["ema20"]) if not np.isnan(row["ema20"]) else np.nan
                    if not np.isnan(ema20):
                        if direction > 0:
                            stop_price = max(stop_price, ema20)
                        else:
                            stop_price = min(stop_price, ema20)

            # Time stops
            time_exit = False
            time_px = close
            if params.time_stop_bars is not None and bars_held >= params.time_stop_bars:
                time_exit = True
            if params.time_stop_hhmm is not None and _ny_hhmm(ts) >= params.time_stop_hhmm:
                time_exit = True

            stop_hit = _hit_stop(direction, low, high, stop_price)
            t1_hit = t1_pending and _hit_target(direction, low, high, position.t1)
            t2_hit = (partial < 1.0) and _hit_target(direction, low, high, position.t2)

            if stop_hit:
                exit_px = stop_price
                slip = _slip_dollars(exit_px, params)
                # adverse: long sells lower, short covers higher
                fill = exit_px - direction * slip
                piece = size_remaining
                move = direction * (fill - position.entry_price)
                add = (move / position.risk) * piece
                position.pnl_r += add
                position.pnl_price += move * piece
                position.hit_stop = True
                position.exit_time = ts
                position.exit_price = fill
                position.bars_held = bars_held
                position.outcome = "stop" if not position.hit_t1 else "stop_after_t1"
                if not position.hit_t1:
                    sk = (position.entry_time.tz_convert("America/New_York").date(), direction)
                    stops_count[sk] = stops_count.get(sk, 0) + 1
                realized_r += add
                size_remaining = 0.0
                trades.append(position)
                position = None
            else:
                if t1_hit:
                    slip = _slip_dollars(position.t1, params)
                    fill = position.t1 - direction * slip
                    piece = partial
                    move = direction * (fill - position.entry_price)
                    add = (move / position.risk) * piece
                    position.pnl_r += add
                    position.pnl_price += move * piece
                    position.hit_t1 = True
                    t1_pending = False
                    size_remaining = 1.0 - partial
                    # BE stop after partial (before trail)
                    stop_price = position.entry_price
                    realized_r += add
                    if size_remaining <= 1e-12:
                        position.exit_time = ts
                        position.exit_price = fill
                        position.bars_held = bars_held
                        position.outcome = "t1_full"
                        size_remaining = 0.0
                        trades.append(position)
                        position = None

                if position is not None and size_remaining > 0 and t2_hit:
                    slip = _slip_dollars(position.t2, params)
                    fill = position.t2 - direction * slip
                    piece = size_remaining
                    move = direction * (fill - position.entry_price)
                    add = (move / position.risk) * piece
                    position.pnl_r += add
                    position.pnl_price += move * piece
                    position.hit_t2 = True
                    position.exit_time = ts
                    position.exit_price = fill
                    position.bars_held = bars_held
                    position.outcome = "t2"
                    realized_r += add
                    size_remaining = 0.0
                    trades.append(position)
                    position = None

                if position is not None and size_remaining > 0 and time_exit:
                    slip = _slip_dollars(time_px, params)
                    fill = time_px - direction * slip
                    piece = size_remaining
                    move = direction * (fill - position.entry_price)
                    add = (move / position.risk) * piece
                    position.pnl_r += add
                    position.pnl_price += move * piece
                    position.exit_time = ts
                    position.exit_price = fill
                    position.bars_held = bars_held
                    position.outcome = "time_stop"
                    realized_r += add
                    size_remaining = 0.0
                    trades.append(position)
                    position = None

        # Entry
        if position is None and bool(sig["entry_signal"]):
            direction = int(sig["entry_dir"])
            cap_ok = True
            if direction != 0 and params.max_entries_per_side_day is not None:
                day_key = (ts.tz_convert("America/New_York").date(), direction)
                cap_ok = entries_count.get(day_key, 0) < int(params.max_entries_per_side_day)
            if direction != 0 and params.max_stops_per_side_day is not None:
                sk2 = (ts.tz_convert("America/New_York").date(), direction)
                cap_ok = cap_ok and stops_count.get(sk2, 0) < int(params.max_stops_per_side_day)
            if direction != 0 and cap_ok and _passes_entry_filters(direction, row, sig, params, ts):
                raw_entry = close
                slip = _slip_dollars(raw_entry, params)
                entry = raw_entry + direction * slip  # adverse entry

                if params.levels_from == "retest":
                    if np.isnan(atr_i) or atr_i <= 0:
                        atr_use = np.nan
                    else:
                        atr_use = atr_i
                    if not np.isnan(atr_use):
                        stop, t1, t2 = _rebuild_levels(direction, entry, atr_use, params)
                    else:
                        stop = t1 = t2 = np.nan
                else:
                    # Start from engine breakout levels, optionally rescale stop/t1/t2 multiples
                    # using breakout risk geometry relative to breakout stop distance.
                    stop_e = float(sig["stop"])
                    t1_e = float(sig["t1"])
                    t2_e = float(sig["t2"])
                    if params.stop_atr is None and params.t1_atr is None and params.t2_atr is None:
                        # Keep engine levels but shift by entry slip so risk uses filled entry
                        stop, t1, t2 = stop_e, t1_e, t2_e
                    else:
                        # Rebuild from filled entry using ATR inferred from engine stop distance
                        # engine stop distance ~= stop_atr * atr at breakout
                        eng_stop_dist = abs(raw_entry - stop_e)  # approx; engine used breakout close
                        # Prefer bar ATR at entry for rebuild when overrides present
                        atr_use = atr_i if not np.isnan(atr_i) and atr_i > 0 else eng_stop_dist / params.engine.stop_atr
                        stop, t1, t2 = _rebuild_levels(direction, entry, atr_use, params)

                if not (np.isnan(stop) or np.isnan(t1) or np.isnan(t2)):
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
                        setattr(position, "level_src", str(sig.get("level_src", "pivot")))
                        size_remaining = 1.0
                        stop_price = stop
                        t1_pending = True
                        entry_i = i
                        if params.max_entries_per_side_day is not None:
                            entries_count[day_key] = entries_count.get(day_key, 0) + 1

        equity_points.append((ts, realized_r + _open_mtm_r(position, size_remaining, close)))

    if position is not None:
        last_ts = index[-1]
        last_close = float(bars.iloc[-1]["close"])
        slip = _slip_dollars(last_close, params)
        fill = last_close - position.direction * slip
        move = position.direction * (fill - position.entry_price)
        add = (move / position.risk) * size_remaining
        position.pnl_r += add
        position.pnl_price += move * size_remaining
        position.exit_time = last_ts
        position.exit_price = fill
        position.outcome = "eod"
        position.bars_held = len(index) - 1 - entry_i
        realized_r += add
        trades.append(position)
        equity_points[-1] = (last_ts, realized_r)

    equity = pd.Series(
        [v for _, v in equity_points],
        index=pd.DatetimeIndex([t for t, _ in equity_points]),
        name="equity_r",
    )
    metrics = compute_metrics(trades, equity, ticker=ticker)
    # annotate session buckets on trades for TOD analysis
    for t in trades:
        setattr(t, "session_bucket", _session_bucket(t.entry_time))
    return BacktestResult(trades=trades, equity_r=equity, metrics=metrics, ticker=ticker)


def simulate_universe(
    data: dict[str, pd.DataFrame],
    params: SimParams,
) -> tuple[list[Trade], dict[str, BacktestResult], dict[str, Any]]:
    per: dict[str, BacktestResult] = {}
    all_trades: list[Trade] = []
    for ticker, df in data.items():
        per[ticker] = simulate(df, ticker, params)
        all_trades.extend(per[ticker].trades)
    overall = compute_metrics(all_trades, ticker="ALL")
    return all_trades, per, overall
