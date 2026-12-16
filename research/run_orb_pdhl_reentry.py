#!/usr/bin/env python3
"""
Backtest ORB levels, prior-day H/L emphasis and a re-entry cap (all default-off
research flags) against the production baseline.

Usage:  PYTHONPATH=. python -m research.run_orb_pdhl_reentry [--out DIR]

Method (same as research/run_optimization.py unless noted):
  * $0.01/share slippage each side on entry and every exit.
  * 8-ticker default watchlist, 5m RTH bars (~59 sessions from Yahoo).
  * IN-SAMPLE = first 40 NY sessions, OUT-OF-SAMPLE = the rest.
    DEVIATION: the strategy is run once on the full history and TRADES are split
    by entry date (the old script re-ran the engine on each slice, which makes
    the OOS slice re-warm daily EMAs / prior-day levels from scratch).
  * Portfolio max drawdown here is computed on trades sorted by exit time
    (the old script concatenated per-ticker trade lists).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tlc.backtest import compute_metrics
from tlc.config import EngineConfig
from tlc.data import DEFAULT_TICKERS, load_tickers
from research.simulator import SimParams, clear_engine_cache, simulate

ROOT = Path(__file__).resolve().parents[1]
IS_DAYS = 40
NY = "America/New_York"


def eng(**kw: Any) -> EngineConfig:
    return EngineConfig.from_dict({**EngineConfig().to_dict(), **kw})


def sp(name: str, orb: int | None = None, pdhl: str = "off", block: float | None = None,
       cap: int | None = None, ts1545: bool = False, stopcap: int | None = None, **extra: Any) -> SimParams:
    cfg = eng(
        use_orb=orb is not None,
        orb_minutes=orb or 15,
        pdhl_mode=pdhl,
        pdhl_block=block is not None,
        pdhl_block_atr=block if block is not None else 0.5,
    )
    return SimParams(
        name=name, engine=cfg, slip_per_share=0.01,
        max_entries_per_side_day=cap, max_stops_per_side_day=stopcap,
        time_stop_hhmm=1545 if ts1545 else None, **extra,
    )


def build() -> list[tuple[str, str, SimParams]]:
    """(group, name, params)"""
    v: list[tuple[str, str, SimParams]] = []
    v.append(("baseline", "baseline", sp("baseline")))
    v.append(("baseline", "baseline+1545", sp("baseline+1545", ts1545=True)))
    # each alone
    v += [("alone", "orb15", sp("orb15", orb=15)),
          ("alone", "orb30", sp("orb30", orb=30)),
          ("alone", "pdhl_extra", sp("pdhl_extra", pdhl="extra")),
          ("alone", "pdhl_only", sp("pdhl_only", pdhl="only")),
          ("alone", "pdhl_block0.5", sp("pdhl_block0.5", block=0.5)),
          ("alone", "pdhl_block2.0", sp("pdhl_block2.0", block=2.0)),
          ("alone", "cap1", sp("cap1", cap=1)),
          ("alone", "cap2", sp("cap2", cap=2))]
    # ORB + PDHL
    for o in (15, 30):
        v.append(("orb+pdhl", f"orb{o}+pdhl_extra", sp(f"orb{o}+pdhl_extra", orb=o, pdhl="extra")))
        v.append(("orb+pdhl", f"orb{o}+pdhl_extra+block0.5", sp(f"orb{o}+pdhl_extra+block0.5", orb=o, pdhl="extra", block=0.5)))
    v.append(("orb+pdhl", "pdhl_extra+block0.5", sp("pdhl_extra+block0.5", pdhl="extra", block=0.5)))
    # each combined with cap
    for cap in (1, 2):
        v += [("with_cap", f"orb15+cap{cap}", sp(f"orb15+cap{cap}", orb=15, cap=cap)),
              ("with_cap", f"orb30+cap{cap}", sp(f"orb30+cap{cap}", orb=30, cap=cap)),
              ("with_cap", f"pdhl_extra+cap{cap}", sp(f"pdhl_extra+cap{cap}", pdhl="extra", cap=cap)),
              ("with_cap", f"pdhl_block0.5+cap{cap}", sp(f"pdhl_block0.5+cap{cap}", block=0.5, cap=cap)),
              ]
    # all three
    for o in (15, 30):
        for cap in (1, 2):
            n = f"ALL3:orb{o}+pdhl_extra+block0.5+cap{cap}"
            v.append(("all3", n, sp(n, orb=o, pdhl="extra", block=0.5, cap=cap)))
    # bonus: cap on stop-outs rather than entries
    for sc in (1, 2):
        v.append(("stopcap", f"stopcap{sc}", sp(f"stopcap{sc}", stopcap=sc)))
        v.append(("stopcap", f"orb30+stopcap{sc}", sp(f"orb30+stopcap{sc}", orb=30, stopcap=sc)))
    # with 15:45 flatten
    for g, n, p in list(v):
        if g in ("alone", "with_cap", "all3", "orb+pdhl", "stopcap"):
            v.append(("with_1545", n + "+1545", p.with_updates(name=n + "+1545", time_stop_hhmm=1545)))
    return v


def run_variant(data: dict[str, pd.DataFrame], params: SimParams) -> pd.DataFrame:
    rows = []
    for t, df in data.items():
        res = simulate(df, t, params)
        for tr in res.trades:
            rows.append({
                "ticker": t, "direction": tr.direction, "entry_time": tr.entry_time,
                "exit_time": tr.exit_time, "pnl_r": tr.pnl_r, "outcome": tr.outcome,
                "level_src": getattr(tr, "level_src", "pivot"),
            })
    df_ = pd.DataFrame(rows, columns=["ticker", "direction", "entry_time", "exit_time", "pnl_r", "outcome", "level_src"])
    if len(df_):
        df_["day"] = pd.to_datetime(df_["entry_time"]).dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    else:
        df_["day"] = pd.NaT
    return df_


def stats(tr: pd.DataFrame) -> dict[str, float]:
    n = len(tr)
    if n == 0:
        return dict(trades=0, win=np.nan, avg_r=np.nan, total_r=0.0, pf=np.nan, max_dd=0.0, t=np.nan)
    r = tr.sort_values("exit_time")["pnl_r"].to_numpy(float)
    gw, gl = r[r > 0].sum(), -r[r < 0].sum()
    curve = np.cumsum(r)
    dd = float((curve - np.maximum.accumulate(curve)).min())
    sd = r.std(ddof=1) if n > 1 else np.nan
    return dict(trades=n, win=float((r > 0).mean()), avg_r=float(r.mean()), total_r=float(r.sum()),
                pf=float(gw / gl) if gl > 0 else np.nan, max_dd=dd,
                t=float(r.mean() / (sd / np.sqrt(n))) if n > 1 and sd > 0 else np.nan)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "reports"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    clear_engine_cache()
    data = load_tickers(list(DEFAULT_TICKERS), prefer_cache=True)
    ref = next(iter(data.values()))
    days = sorted(pd.Index(ref.index.tz_convert(NY).tz_localize(None).normalize().unique()))
    split_day = days[IS_DAYS]
    print(f"sessions={len(days)} {days[0].date()}..{days[-1].date()} IS<{split_day.date()} (IS={IS_DAYS}, OOS={len(days)-IS_DAYS})")

    variants = build()
    results: dict[str, pd.DataFrame] = {}
    rows: list[dict[str, Any]] = []
    base_tickers: dict[str, dict] = {}
    for i, (grp, name, p) in enumerate(variants):
        print(f"[{i+1}/{len(variants)}] {name}", flush=True)
        tr = run_variant(data, p)
        results[name] = tr
    # baselines for breadth
    def per_ticker(tr: pd.DataFrame) -> dict[str, float]:
        return {t: (tr[tr.ticker == t]["pnl_r"].mean() if (tr.ticker == t).any() else np.nan) for t in data}

    def breadth(tr: pd.DataFrame, btr: pd.DataFrame) -> int:
        a, b = per_ticker(tr), per_ticker(btr)
        n = 0
        for t in data:
            x = -999 if np.isnan(a[t]) else a[t]
            y = -999 if np.isnan(b[t]) else b[t]
            if x > y + 1e-9:
                n += 1
        return n

    base = results["baseline"]
    base1545 = results["baseline+1545"]
    for grp, name, p in variants:
        tr = results[name]
        is_ = tr[tr.day < split_day]
        oos = tr[tr.day >= split_day]
        nt = tr[tr.ticker != "TSLA"]
        oos_nt = oos[oos.ticker != "TSLA"]
        s_all, s_is, s_oos, s_nt, s_oos_nt = map(stats, (tr, is_, oos, nt, oos_nt))
        ref_tr = base1545 if name.endswith("+1545") else base
        b_oos = ref_tr[ref_tr.day >= split_day]
        src = tr["level_src"].value_counts().to_dict() if len(tr) else {}
        flags = []
        if s_all["trades"] < 60:
            flags.append("n<60")
        if s_oos["trades"] < 20:
            flags.append("OOS n<20")
        if not (s_all["t"] > 2):
            flags.append("|t|<2")
        rows.append({
            "group": grp, "variant": name,
            "trades": s_all["trades"], "win_pct": 100 * s_all["win"], "avg_r": s_all["avg_r"],
            "total_r": s_all["total_r"], "pf": s_all["pf"], "max_dd_r": s_all["max_dd"], "t_stat": s_all["t"],
            "is_trades": s_is["trades"], "is_avg_r": s_is["avg_r"],
            "oos_trades": s_oos["trades"], "oos_avg_r": s_oos["avg_r"], "oos_total_r": s_oos["total_r"],
            "exTSLA_trades": s_nt["trades"], "exTSLA_avg_r": s_nt["avg_r"], "exTSLA_total_r": s_nt["total_r"],
            "exTSLA_oos_avg_r": s_oos_nt["avg_r"],
            "tickers_improved_full": breadth(tr, ref_tr),
            "tickers_improved_oos": breadth(oos, b_oos),
            "orb_trades": src.get("orb", 0), "pdhl_trades": src.get("pdhl", 0),
            "flags": ",".join(flags),
        })
    res = pd.DataFrame(rows)
    res.to_csv(out / "orb_pdhl_reentry.csv", index=False)
    pd.to_pickle({k: v for k, v in results.items()}, out / "_orb_pdhl_trades.pkl")
    print(res[["variant", "trades", "win_pct", "avg_r", "total_r", "pf", "max_dd_r", "oos_trades", "oos_avg_r",
               "exTSLA_avg_r", "tickers_improved_full", "tickers_improved_oos", "flags"]].round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
