from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from tlc.config import EngineConfig
from tlc import indicators as ind


REQUIRED_COLS = ("open", "high", "low", "close", "volume")


@dataclass
class EngineResult:
    bars: pd.DataFrame
    signals: pd.DataFrame
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def bull_breaks(self) -> pd.DataFrame:
        return self.signals[self.signals["bull_break"]]

    @property
    def bear_breaks(self) -> pd.DataFrame:
        return self.signals[self.signals["bear_break"]]

    @property
    def entries(self) -> pd.DataFrame:
        return self.signals[self.signals["entry_signal"]]


class TLCEngine:
    """
    Bar-by-bar TLC Pro Phase 1 engine mirroring the Pine companion.

    State machine (confirmed bars only, matching Pine order):
      NONE --bull/bear break--> READY --same bar--> WAIT_FOR_RETEST
      WAIT_FOR_RETEST --in_zone--> READY  (persists until next bar's READY→WAIT)
      WAIT_FOR_RETEST --retest_count > retest_bars--> EXPIRED --> NONE
      active --close beyond level±ATR--> INVALIDATED --> NONE

    Entry signal for the backtester: retest confirmation (in_zone while
    WAIT_FOR_RETEST), which is when Pine sets state back to READY.
    """

    def __init__(self, config: EngineConfig | None = None):
        self.config = config or EngineConfig()

    def run(self, ohlcv: pd.DataFrame, ticker: str = "") -> EngineResult:
        df = self._normalize(ohlcv)
        cfg = self.config
        enriched = self._compute_indicators(df)
        enriched = self._attach_mtf(enriched)

        n = len(enriched)
        state = "NONE"
        breakout_level = np.nan
        retest_count = 0
        active_stop = np.nan
        active_t1 = np.nan
        active_t2 = np.nan
        is_bull = True
        last_res = np.nan
        last_sup = np.nan

        states: list[str] = []
        bull_breaks: list[bool] = []
        bear_breaks: list[bool] = []
        entry_signals: list[bool] = []
        entry_dirs: list[int] = []
        stops: list[float] = []
        t1s: list[float] = []
        t2s: list[float] = []
        levels: list[float] = []
        grades: list[str] = []
        scores: list[float] = []
        align_scores: list[float] = []
        atr_exp_flags: list[bool] = []
        tod_flags: list[bool] = []

        closes = enriched["close"].to_numpy(dtype=float)
        highs = enriched["high"].to_numpy(dtype=float)
        lows = enriched["low"].to_numpy(dtype=float)
        atrs = enriched["atr"].to_numpy(dtype=float)
        rvols = enriched["rvol"].to_numpy(dtype=float)
        phs = enriched["pivot_high"].to_numpy(dtype=float)
        pls = enriched["pivot_low"].to_numpy(dtype=float)
        atr_exp = enriched["atr_expanding"].to_numpy(dtype=bool)
        tod_ok_arr = enriched["tod_ok"].to_numpy(dtype=bool)
        mtf_bull_arr = enriched["mtf_bull"].to_numpy(dtype=bool)
        mtf_bear_arr = enriched["mtf_bear"].to_numpy(dtype=bool)
        align_arr = enriched["align_score"].to_numpy(dtype=float)
        tlc_arr = enriched["tlc_score"].to_numpy(dtype=float)
        grade_arr = enriched["grade"].to_numpy()

        pdh_arr = enriched["pdh"].to_numpy(dtype=float)
        pdl_arr = enriched["pdl"].to_numpy(dtype=float)
        orbh_arr = enriched["orb_high"].to_numpy(dtype=float)
        orbl_arr = enriched["orb_low"].to_numpy(dtype=float)
        use_orb = bool(cfg.use_orb)
        pdhl_mode = cfg.pdhl_mode
        level_srcs: list[str] = []
        src_level = "pivot"

        target_ok = cfg.target_ok()
        effective_mtf = cfg.effective_mtf()  # noqa: F841 — already baked into mtf_* cols

        for i in range(n):
            # Update last pivot levels when a new pivot confirms
            if not np.isnan(phs[i]):
                last_res = phs[i]
            if not np.isnan(pls[i]):
                last_sup = pls[i]

            atr_i = atrs[i]
            close_i = closes[i]
            high_i = highs[i]
            low_i = lows[i]
            rvol_i = rvols[i]

            filters_ok = (
                (not cfg.use_atr_expansion or bool(atr_exp[i]))
                and bool(tod_ok_arr[i])
                and target_ok
            )

            # Candidate breakout levels (default: last pivot only == production)
            bull_lvl, bull_src = self._pick_level(
                +1, close_i, atr_i, last_res, orbh_arr[i] if use_orb else np.nan,
                pdh_arr[i], pdhl_mode,
            )
            bear_lvl, bear_src = self._pick_level(
                -1, close_i, atr_i, last_sup, orbl_arr[i] if use_orb else np.nan,
                pdl_arr[i], pdhl_mode,
            )
            base_bull = (
                not np.isnan(bull_lvl)
                and not np.isnan(atr_i)
                and not np.isnan(rvol_i)
                and rvol_i >= cfg.rvol_thresh
                and (not cfg.use_mtf or bool(mtf_bull_arr[i]))
            )
            base_bear = (
                not np.isnan(bear_lvl)
                and not np.isnan(atr_i)
                and not np.isnan(rvol_i)
                and rvol_i >= cfg.rvol_thresh
                and (not cfg.use_mtf or bool(mtf_bear_arr[i]))
            )

            bull_break = bool(base_bull and filters_ok)
            bear_break = bool(base_bear and filters_ok)
            entry_signal = False
            entry_dir = 0

            # --- State machine (Pine order) ---
            if bull_break and state == "NONE":
                state = "READY"
                is_bull = True
                breakout_level = bull_lvl
                src_level = bull_src
                active_stop = close_i - cfg.stop_atr * atr_i
                active_t1 = close_i + cfg.t1_atr * atr_i
                active_t2 = close_i + cfg.t2_atr * atr_i
                retest_count = 0

            if bear_break and state == "NONE":
                state = "READY"
                is_bull = False
                breakout_level = bear_lvl
                src_level = bear_src
                active_stop = close_i + cfg.stop_atr * atr_i
                active_t1 = close_i - cfg.t1_atr * atr_i
                active_t2 = close_i - cfg.t2_atr * atr_i
                retest_count = 0

            if state == "READY":
                state = "WAIT_FOR_RETEST"
                retest_count = 0

            if state == "WAIT_FOR_RETEST":
                retest_count += 1
                tol = cfg.retest_tol * atr_i
                if is_bull:
                    in_zone = (low_i <= breakout_level + tol) and (close_i > breakout_level)
                else:
                    in_zone = (high_i >= breakout_level - tol) and (close_i < breakout_level)
                if in_zone and not np.isnan(breakout_level):
                    state = "READY"
                    entry_signal = True
                    entry_dir = 1 if is_bull else -1
                    if cfg.pdhl_block and self._pdhl_blocked(
                        entry_dir, close_i, atr_i, pdh_arr[i], pdl_arr[i]
                    ):
                        entry_signal = False
                        entry_dir = 0
                if retest_count > cfg.retest_bars:
                    state = "EXPIRED"
                    breakout_level = np.nan

            if state != "NONE" and not np.isnan(breakout_level):
                if is_bull and close_i < breakout_level - atr_i:
                    state = "INVALIDATED"
                if (not is_bull) and close_i > breakout_level + atr_i:
                    state = "INVALIDATED"

            end_stop = active_stop
            end_t1 = active_t1
            end_t2 = active_t2
            end_level = breakout_level

            if state in ("EXPIRED", "INVALIDATED"):
                state = "NONE"
                breakout_level = np.nan
                active_stop = np.nan
                active_t1 = np.nan
                active_t2 = np.nan
                end_stop = np.nan
                end_t1 = np.nan
                end_t2 = np.nan
                end_level = np.nan

            states.append(state)
            bull_breaks.append(bull_break)
            bear_breaks.append(bear_break)
            entry_signals.append(entry_signal)
            entry_dirs.append(entry_dir)
            stops.append(end_stop)
            t1s.append(end_t1)
            t2s.append(end_t2)
            levels.append(end_level)
            level_srcs.append(src_level if end_level == end_level else "")
            grades.append(str(grade_arr[i]))
            scores.append(float(tlc_arr[i]) if not np.isnan(tlc_arr[i]) else np.nan)
            align_scores.append(float(align_arr[i]) if not np.isnan(align_arr[i]) else np.nan)
            atr_exp_flags.append(bool(atr_exp[i]))
            tod_flags.append(bool(tod_ok_arr[i]))

        signals = pd.DataFrame(
            {
                "state": states,
                "bull_break": bull_breaks,
                "bear_break": bear_breaks,
                "entry_signal": entry_signals,
                "entry_dir": entry_dirs,
                "breakout_level": levels,
                "level_src": level_srcs,
                "stop": stops,
                "t1": t1s,
                "t2": t2s,
                "tlc_score": scores,
                "grade": grades,
                "align_score": align_scores,
                "atr_expanding": atr_exp_flags,
                "tod_ok": tod_flags,
            },
            index=enriched.index,
        )
        signals["ticker"] = ticker

        summary = {
            "ticker": ticker,
            "bars": n,
            "bull_breaks": int(sum(bull_breaks)),
            "bear_breaks": int(sum(bear_breaks)),
            "entries": int(sum(entry_signals)),
            "final_state": states[-1] if states else "NONE",
            "final_grade": grades[-1] if grades else "REJECT",
            "final_score": scores[-1] if scores else np.nan,
            "config": cfg.to_dict(),
        }
        return EngineResult(bars=enriched, signals=signals, summary=summary)

    def _pick_level(
        self,
        side: int,
        close: float,
        atr: float,
        pivot: float,
        orb: float,
        pd_level: float,
        pdhl_mode: str,
    ) -> tuple[float, str]:
        """
        Choose the breakout level for this bar. side=+1 bull / -1 bear.

        A candidate qualifies when close is beyond it by >= atr_exceed * ATR.
        Default config (no ORB, pdhl_mode "off") only ever considers the last
        pivot, i.e. exactly the original engine behaviour.
        Priority: prior-day level (extra/only) > the most extended qualifying
        level among pivot/ORB (bull: highest, bear: lowest -> nearest to price).
        Returns (nan, "") when nothing qualifies.
        """
        if np.isnan(atr):
            return (np.nan, "")
        need = self.config.atr_exceed * atr

        def ok(level: float) -> bool:
            if level is None or np.isnan(level):
                return False
            return side * (close - level) > 0 and side * (close - level) >= need

        passes = ok

        if pdhl_mode in ("extra", "only") and passes(pd_level):
            return (float(pd_level), "pdhl")
        if pdhl_mode == "only":
            return (np.nan, "")
        cands: list[tuple[float, str]] = []
        if passes(pivot):
            cands.append((float(pivot), "pivot"))
        if passes(orb):
            cands.append((float(orb), "orb"))
        if not cands:
            return (np.nan, "")
        # nearest to price == highest for bull, lowest for bear
        pick = max(cands, key=lambda c: side * c[0])
        return pick

    def _normalize(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        df = ohlcv.copy()
        df.columns = [str(c).lower() for c in df.columns]
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"OHLCV missing columns: {missing}")
        if not isinstance(df.index, pd.DatetimeIndex):
            if "datetime" in df.columns:
                df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
                df = df.set_index("datetime")
            elif "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
                df = df.set_index("timestamp")
            else:
                raise ValueError("OHLCV needs a DatetimeIndex or datetime/timestamp column")
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df

    def _compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        out = df.copy()
        out["ema5"] = ind.ema(out["close"], cfg.ema5_len)
        out["ema10"] = ind.ema(out["close"], cfg.ema10_len)
        out["ema20"] = ind.ema(out["close"], cfg.ema20_len)
        out["ema50"] = ind.ema(out["close"], cfg.ema50_len)
        out["rsi"] = ind.rsi(out["close"], cfg.rsi_len)
        out["atr"] = ind.atr(out["high"], out["low"], out["close"], cfg.atr_len)
        _, _, hist = ind.macd(out["close"])
        out["macd_hist"] = hist
        out["vwap"] = ind.session_vwap(
            out["high"], out["low"], out["close"], out["volume"], out.index, cfg.timezone
        )
        out["rvol"] = ind.rvol(out["volume"], 20)
        out["pivot_high"] = ind.pivot_high(out["high"], cfg.pivot_left, cfg.pivot_right)
        out["pivot_low"] = ind.pivot_low(out["low"], cfg.pivot_left, cfg.pivot_right)
        out["atr_expanding"] = out["atr"] > out["atr"].shift(cfg.atr_expansion_bars)
        out["tod_ok"] = self._tod_ok(out.index)
        self._attach_day_levels(out)
        out["dir5"] = [
            ind.align_emas(a, b, c)
            for a, b, c in zip(out["ema5"], out["ema10"], out["ema20"], strict=True)
        ]
        return out

    def _attach_day_levels(self, out: pd.DataFrame) -> None:
        """Add prior-day high/low and opening-range high/low columns (in place)."""
        cfg = self.config
        ny = out.index.tz_convert(cfg.timezone)
        day = pd.Series(ny.normalize().tz_localize(None), index=out.index)
        minutes = np.asarray(ny.hour) * 60 + np.asarray(ny.minute)
        rth = (minutes >= cfg.session_open_min) & (minutes < cfg.session_close_min)
        hi = out["high"].where(rth)
        lo = out["low"].where(rth)
        day_hi = hi.groupby(day).max()
        day_lo = lo.groupby(day).min()
        prev_hi = day_hi.shift(1)
        prev_lo = day_lo.shift(1)
        out["pdh"] = day.map(prev_hi).to_numpy(dtype=float)
        out["pdl"] = day.map(prev_lo).to_numpy(dtype=float)

        n = int(cfg.orb_minutes)
        in_range = (minutes >= cfg.session_open_min) & (minutes < cfg.session_open_min + n)
        orb_hi = out["high"].where(in_range).groupby(day).max()
        orb_lo = out["low"].where(in_range).groupby(day).min()
        done = minutes >= cfg.session_open_min + n  # range complete when bar opens after it
        out["orb_high"] = np.where(done, day.map(orb_hi).to_numpy(dtype=float), np.nan)
        out["orb_low"] = np.where(done, day.map(orb_lo).to_numpy(dtype=float), np.nan)

    def _pdhl_blocked(self, direction: int, close: float, atr: float, pdh: float, pdl: float) -> bool:
        """
        True when an entry runs INTO an unbroken prior-day level:
        a short with price still above PDL by <= pdhl_block_atr ATR, or a long
        with price still below PDH by <= pdhl_block_atr ATR. Once the level is
        broken (price beyond it) the entry is allowed.
        """
        if np.isnan(atr):
            return False
        reach = self.config.pdhl_block_atr * atr
        if direction < 0 and not np.isnan(pdl):
            return 0 <= (close - pdl) <= reach
        if direction > 0 and not np.isnan(pdh):
            return 0 <= (pdh - close) <= reach
        return False

    def _tod_ok(self, index: pd.DatetimeIndex) -> pd.Series:
        cfg = self.config
        if not cfg.use_tod_filter:
            return pd.Series(True, index=index)
        ny = index.tz_convert(cfg.timezone)
        current_min = np.asarray(ny.hour) * 60 + np.asarray(ny.minute)
        minutes_from_open = current_min - cfg.session_open_min
        minutes_to_close = cfg.session_close_min - current_min
        ok = (minutes_from_open >= cfg.open_exclude_min) & (minutes_to_close >= cfg.close_exclude_min)
        return pd.Series(np.asarray(ok, dtype=bool), index=index)

    def _attach_mtf(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Resample base bars to 15m / 60m / 1D, compute EMA stacks, map back
        without lookahead (shift 1 on HTF so only completed bars are visible).
        """
        cfg = self.config
        out = df.copy()

        def htf_dirs(rule: str, e_lens: tuple[int, int, int]) -> pd.Series:
            htf = ind.resample_ohlcv(df[["open", "high", "low", "close", "volume"]], rule)
            if htf.empty:
                return pd.Series(0, index=df.index)
            e1 = ind.ema(htf["close"], e_lens[0])
            e2 = ind.ema(htf["close"], e_lens[1])
            e3 = ind.ema(htf["close"], e_lens[2])
            dirs = pd.Series(
                [ind.align_emas(a, b, c) for a, b, c in zip(e1, e2, e3, strict=True)],
                index=htf.index,
            )
            # Only use completed HTF bar: shift by 1 before reindexing
            dirs = dirs.shift(1)
            aligned = dirs.reindex(df.index, method="ffill").fillna(0).astype(int)
            return aligned

        # Infer base timeframe; default assumptions for 5m data
        dir15 = htf_dirs("15min", (5, 10, 20))
        dir60 = htf_dirs("60min", (5, 10, 20))
        dird = htf_dirs("1D", (9, 21, 50))

        out["dir15"] = dir15
        out["dir60"] = dir60
        out["dird"] = dird
        out["align_score"] = (
            out["dir5"].astype(float) * 1
            + out["dir15"].astype(float) * 2
            + out["dir60"].astype(float) * 3
            + out["dird"].astype(float) * 4
        ) / 10.0

        eff = cfg.effective_mtf()
        out["mtf_bull"] = out["align_score"] >= eff
        out["mtf_bear"] = out["align_score"] <= -eff

        # Approximate TLC scoring (mirrors Pine)
        rsi = out["rsi"]
        hist = out["macd_hist"]
        rvol = out["rvol"]
        score_mtf = out["align_score"].abs() * 25
        score_struct = 15.0
        score_mom = np.where(rsi > 55, 8, np.where(rsi < 45, 8, 3)) + np.where(
            hist > hist.shift(1), 7, 0
        )
        score_vol = np.where(
            rvol >= cfg.rvol_thresh,
            15.0,
            (rvol / cfg.rvol_thresh) * 15.0,
        )
        score_trend = np.where(
            (out["dir5"] == 1) | (out["dir5"] == -1), 8, 3
        ) + np.where(out["ema5"] > out["ema5"].shift(1), 7, 0)
        score_conf = 8.0
        out["tlc_score"] = score_mtf + score_struct + score_mom + score_vol + score_trend + score_conf
        out["grade"] = np.where(
            out["tlc_score"] >= 90,
            "A+",
            np.where(
                out["tlc_score"] >= 80,
                "A",
                np.where(out["tlc_score"] >= 70, "B", "REJECT"),
            ),
        )
        return out
