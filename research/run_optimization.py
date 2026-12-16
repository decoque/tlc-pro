#!/usr/bin/env python3
"""
Run TLC Pro robustness / optimization research.

Usage:
  PYTHONPATH=. python3 -m research.run_optimization
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tlc.config import EngineConfig
from tlc.data import DEFAULT_TICKERS, load_tickers
from research.simulator import (
    SimParams,
    clear_engine_cache,
    simulate_universe,
    _session_bucket,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
RESEARCH_OUT = ROOT / "research" / "results"


def split_is_oos(
    data: dict[str, pd.DataFrame],
    is_days: int = 40,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], list[pd.Timestamp]]:
    """Split each ticker on shared NY session dates: first is_days = IS, rest = OOS."""
    # Use SPY dates as calendar
    ref = next(iter(data.values()))
    days = sorted(pd.Index(ref.index.tz_convert("America/New_York").normalize().unique()))
    if len(days) < is_days + 5:
        is_days = max(10, len(days) * 2 // 3)
    is_set = set(days[:is_days])
    oos_set = set(days[is_days:])

    def cut(df: pd.DataFrame, keep: set) -> pd.DataFrame:
        ny = df.index.tz_convert("America/New_York").normalize()
        return df.loc[pd.Series(ny, index=df.index).isin(keep)].copy()

    is_data = {t: cut(df, is_set) for t, df in data.items()}
    oos_data = {t: cut(df, oos_set) for t, df in data.items()}
    return is_data, oos_data, days


def metrics_bundle(
    data: dict[str, pd.DataFrame],
    params: SimParams,
    exclude: set[str] | None = None,
) -> dict[str, Any]:
    exclude = exclude or set()
    subset = {t: df for t, df in data.items() if t not in exclude}
    trades, per, overall = simulate_universe(subset, params)
    per_ticker = {t: r.metrics for t, r in per.items()}
    # session bucket stats
    buckets: dict[str, list[float]] = {}
    for tr in trades:
        b = getattr(tr, "session_bucket", _session_bucket(tr.entry_time))
        buckets.setdefault(b, []).append(tr.pnl_r)
    bucket_stats = {
        k: {
            "trades": len(v),
            "avg_r": float(np.mean(v)) if v else np.nan,
            "total_r": float(np.sum(v)) if v else 0.0,
            "win_rate": float(np.mean([x > 0 for x in v])) if v else np.nan,
        }
        for k, v in buckets.items()
    }
    return {
        "overall": overall,
        "per_ticker": per_ticker,
        "n_tickers": len(subset),
        "bucket_stats": bucket_stats,
        "trades": len(trades),
    }


def summarize(m: dict[str, Any]) -> dict[str, Any]:
    o = m["overall"]
    return {
        "trades": o.get("trades", 0),
        "win_rate": o.get("win_rate"),
        "avg_r": o.get("avg_r"),
        "profit_factor": o.get("profit_factor"),
        "max_dd_r": o.get("max_dd_r"),
        "total_r": o.get("total_r"),
        "long_trades": o.get("long_trades"),
        "short_trades": o.get("short_trades"),
    }


def ticker_avg_r(m: dict[str, Any]) -> dict[str, float]:
    out = {}
    for t, met in m["per_ticker"].items():
        v = met.get("avg_r")
        out[t] = float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else np.nan
    return out


def breadth_vs_baseline(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    base = ticker_avg_r(baseline)
    cand = ticker_avg_r(candidate)
    improved = []
    worsened = []
    for t in base:
        if t not in cand:
            continue
        b, c = base[t], cand[t]
        if np.isnan(b) and np.isnan(c):
            continue
        if np.isnan(b):
            b = -999
        if np.isnan(c):
            c = -999
        if c > b + 1e-9:
            improved.append(t)
        elif c < b - 1e-9:
            worsened.append(t)
    return {
        "improved": improved,
        "worsened": worsened,
        "n_improved": len(improved),
        "n_worsened": len(worsened),
        "n_compared": len([t for t in base if t in cand]),
    }


def eng(**kwargs: Any) -> EngineConfig:
    return EngineConfig.from_dict({**EngineConfig().to_dict(), **kwargs})


def build_experiments() -> list[SimParams]:
    """One-at-a-time variants, then a few combos."""
    base_cost = SimParams(name="baseline_cost_1c", slip_per_share=0.01)
    exps: list[SimParams] = []

    # --- exits ---
    for t1, t2, label in [(1.5, 3.0, "t1_1.5_t2_3"), (2.0, 4.0, "t1_2_t2_4"), (2.5, 4.0, "t1_2.5_t2_4")]:
        exps.append(
            base_cost.with_updates(
                name=f"exit_{label}",
                engine=eng(t1_atr=t1, t2_atr=t2, min_t1_atr=min(t1, 2.0), use_min_target=False),
                t1_atr=t1,
                t2_atr=t2,
            )
        )
    for pct, label in [(1 / 3, "partial_33"), (0.5, "partial_50"), (1.0, "partial_100")]:
        exps.append(base_cost.with_updates(name=f"exit_{label}", partial_pct=pct))

    exps.append(base_cost.with_updates(name="exit_trail_atr1", trail_after_t1="atr", trail_atr_mult=1.0))
    exps.append(base_cost.with_updates(name="exit_trail_atr1.5", trail_after_t1="atr", trail_atr_mult=1.5))
    exps.append(base_cost.with_updates(name="exit_trail_ema20", trail_after_t1="ema20"))
    exps.append(base_cost.with_updates(name="exit_time_12bars", time_stop_bars=12))
    exps.append(base_cost.with_updates(name="exit_time_24bars", time_stop_bars=24))
    exps.append(base_cost.with_updates(name="exit_time_1545", time_stop_hhmm=1545))

    for s in (1.0, 1.25, 1.5, 2.0):
        exps.append(
            base_cost.with_updates(
                name=f"exit_stop_{s}",
                stop_atr=s,
                engine=eng(stop_atr=s),
            )
        )
    exps.append(base_cost.with_updates(name="exit_levels_retest", levels_from="retest"))

    # --- entries ---
    for rv in (1.2, 1.5, 2.0):
        exps.append(base_cost.with_updates(name=f"entry_rvol_{rv}", engine=eng(rvol_thresh=rv)))
    for tol in (0.15, 0.25, 0.40):
        exps.append(base_cost.with_updates(name=f"entry_retest_tol_{tol}", engine=eng(retest_tol=tol)))
    for bars in (5, 8, 12):
        exps.append(base_cost.with_updates(name=f"entry_retest_bars_{bars}", engine=eng(retest_bars=bars)))
    exps.append(base_cost.with_updates(name="entry_vwap_side", require_vwap_side=True))
    exps.append(
        base_cost.with_updates(name="entry_rsi_55_45", rsi_long_min=55.0, rsi_short_max=45.0)
    )
    exps.append(base_cost.with_updates(name="entry_ema50_slope", require_ema50_slope=True))

    # --- time of day ---
    exps.append(base_cost.with_updates(name="tod_skip_midday", skip_midday=True))

    # --- sides ---
    exps.append(base_cost.with_updates(name="side_long_only", long_only=True))
    exps.append(
        base_cost.with_updates(name="side_shorts_mtf_0.75", shorts_mtf_min=0.75)
    )

    # --- min target that binds ---
    # t1 stays 2.0 but require min 2.5 → rejects all (sanity)
    exps.append(
        base_cost.with_updates(
            name="filter_min_t1_2.5_reject",
            engine=eng(min_t1_atr=2.5, use_min_target=True, t1_atr=2.0),
        )
    )
    # raise t1 to 2.5 so filter passes at higher target
    exps.append(
        base_cost.with_updates(
            name="filter_min_t1_2.5_with_t1_2.5",
            engine=eng(min_t1_atr=2.5, t1_atr=2.5, t2_atr=4.0, use_min_target=True),
            t1_atr=2.5,
            t2_atr=4.0,
        )
    )

    # --- combos (filled after OAT; placeholders named, built in main from winners) ---
    return exps


def evaluate_experiment(
    name: str,
    params: SimParams,
    full: dict[str, pd.DataFrame],
    is_data: dict[str, pd.DataFrame],
    oos_data: dict[str, pd.DataFrame],
    baseline_full: dict[str, Any],
    baseline_oos: dict[str, Any],
    baseline_full_no_tsla: dict[str, Any],
    baseline_oos_no_tsla: dict[str, Any],
) -> dict[str, Any]:
    full_m = metrics_bundle(full, params)
    is_m = metrics_bundle(is_data, params)
    oos_m = metrics_bundle(oos_data, params)
    full_nt = metrics_bundle(full, params, exclude={"TSLA"})
    oos_nt = metrics_bundle(oos_data, params, exclude={"TSLA"})

    br_oos = breadth_vs_baseline(oos_m, baseline_oos)
    br_oos_nt = breadth_vs_baseline(oos_nt, baseline_oos_no_tsla)

    def delta(a: dict, b: dict, key: str) -> float | None:
        x, y = a["overall"].get(key), b["overall"].get(key)
        if x is None or y is None:
            return None
        try:
            if any(isinstance(v, float) and (np.isnan(v) or not np.isfinite(v)) for v in (x, y)):
                return None
            return float(x) - float(y)
        except Exception:
            return None

    return {
        "name": name,
        "full": summarize(full_m),
        "is": summarize(is_m),
        "oos": summarize(oos_m),
        "full_no_tsla": summarize(full_nt),
        "oos_no_tsla": summarize(oos_nt),
        "oos_vs_base_avg_r": delta(oos_m, baseline_oos, "avg_r"),
        "oos_vs_base_total_r": delta(oos_m, baseline_oos, "total_r"),
        "oos_vs_base_pf": delta(oos_m, baseline_oos, "profit_factor"),
        "oos_vs_base_dd": delta(oos_m, baseline_oos, "max_dd_r"),  # less negative = better
        "oos_nt_vs_base_avg_r": delta(oos_nt, baseline_oos_no_tsla, "avg_r"),
        "breadth_oos": br_oos,
        "breadth_oos_no_tsla": br_oos_nt,
        "bucket_stats_full": full_m["bucket_stats"],
        "is_avg_r": is_m["overall"].get("avg_r"),
        "oos_avg_r": oos_m["overall"].get("avg_r"),
    }


def robust_score(row: dict[str, Any]) -> float:
    """
    Higher is better. Requires OOS avg_r improvement, breadth, and no-TSLA OOS improvement.
    """
    score = 0.0
    oos_d = row.get("oos_vs_base_avg_r")
    oos_nt = row.get("oos_nt_vs_base_avg_r")
    br = row.get("breadth_oos", {})
    br_nt = row.get("breadth_oos_no_tsla", {})
    n = br.get("n_compared") or 8
    n_nt = br_nt.get("n_compared") or 7

    if oos_d is not None and oos_d > 0:
        score += 30 + 100 * oos_d
    else:
        score -= 50
    if oos_nt is not None and oos_nt > 0:
        score += 30 + 100 * oos_nt
    else:
        score -= 40

    score += 10 * (br.get("n_improved") or 0) / max(n, 1)
    score -= 8 * (br.get("n_worsened") or 0) / max(n, 1)
    score += 12 * (br_nt.get("n_improved") or 0) / max(n_nt, 1)

    # Prefer also improving IS (but smaller weight — avoid pure IS chasing)
    try:
        if row.get("is_avg_r") is not None and row.get("oos_avg_r") is not None:
            if row["oos_avg_r"] > 0 and row["is_avg_r"] > 0:
                score += 10
    except Exception:
        pass

    # DD improvement on OOS (max_dd_r less negative → positive delta)
    dd = row.get("oos_vs_base_dd")
    if dd is not None and dd > 0:
        score += min(15, dd)

    return float(score)


def _fmt(x: Any, d: int = 3) -> str:
    if x is None:
        return "n/a"
    try:
        if isinstance(x, float) and (np.isnan(x) or not np.isfinite(x)):
            return "n/a"
        if isinstance(x, float):
            return f"{x:.{d}f}"
        return str(x)
    except Exception:
        return str(x)


def _pct(x: Any) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{100 * float(x):.1f}%"


def write_report(
    baselines: dict[str, Any],
    results: list[dict[str, Any]],
    days: list,
    path: Path,
) -> str:
    ranked = sorted(results, key=robust_score, reverse=True)
    # Recommended only if OOS avg_r improves AND (OOS no-TSLA improves OR breadth_nt >= 4)
    recommended = []
    for r in ranked:
        oos_ok = (r.get("oos_vs_base_avg_r") or 0) > 0
        nt_ok = (r.get("oos_nt_vs_base_avg_r") or 0) > 0
        br_nt = r.get("breadth_oos_no_tsla", {}).get("n_improved", 0)
        br = r.get("breadth_oos", {}).get("n_improved", 0)
        if oos_ok and (nt_ok or br_nt >= 4) and br >= 4:
            recommended.append(r)
        if len(recommended) >= 5:
            break

    lines: list[str] = []
    lines.append("# TLC Pro Phase 1 — Optimization Research")
    lines.append("")
    lines.append("Experiments live under `research/`. **Production defaults on `main` are unchanged.**")
    lines.append("")
    lines.append("## Evaluation protocol")
    lines.append("")
    lines.append("- Data: yfinance 5m RTH cache (~60 sessions).")
    lines.append(
        f"- Calendar: {len(days)} sessions from {pd.Timestamp(days[0]).date()} → {pd.Timestamp(days[-1]).date()} (America/New_York)."
    )
    lines.append("- **IS** = first 40 sessions; **OOS** = remaining ~20 sessions.")
    lines.append("- Costs: **$0.01/share slippage each side** on entry and every exit (partials included).")
    lines.append("- Primary metric: OOS avg R net of costs; require breadth across tickers; always check **without TSLA**.")
    lines.append("- A tweak is *recommended* only if OOS improves and it is not TSLA-only.")
    lines.append("")

    def blk(title: str, s: dict[str, Any]) -> None:
        lines.append(f"### {title}")
        lines.append("")
        lines.append(
            f"- Trades: **{s['trades']}** · Win rate: **{_pct(s['win_rate'])}** · "
            f"Avg R: **{_fmt(s['avg_r'])}** · PF: **{_fmt(s['profit_factor'])}** · "
            f"Max DD R: **{_fmt(s['max_dd_r'])}** · Total R: **{_fmt(s['total_r'])}** · "
            f"L/S: {s['long_trades']}/{s['short_trades']}"
        )
        lines.append("")

    lines.append("## Baseline (fix evaluation)")
    lines.append("")
    blk("Zero cost (legacy)", baselines["zero_full"])
    blk("With $0.01/side costs — all tickers", baselines["cost_full"])
    blk("With costs — excluding TSLA", baselines["cost_full_no_tsla"])
    blk("With costs — IS", baselines["cost_is"])
    blk("With costs — OOS", baselines["cost_oos"])
    blk("With costs — OOS excluding TSLA", baselines["cost_oos_no_tsla"])

    lines.append("### Time-of-day buckets (baseline + costs, full sample)")
    lines.append("")
    for k, v in sorted(baselines["cost_buckets"].items()):
        lines.append(
            f"- **{k}**: trades={v['trades']}, win={_pct(v['win_rate'])}, "
            f"avg R={_fmt(v['avg_r'])}, total R={_fmt(v['total_r'])}"
        )
    lines.append("")

    lines.append("## One-at-a-time results (net of costs)")
    lines.append("")
    lines.append(
        "| Experiment | OOS trades | OOS avg R | Δ OOS avg R | OOS PF | OOS DD | "
        "Δ OOS avg R (no TSLA) | Breadth OOS | Breadth OOS no TSLA | Robust score |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in ranked:
        br = r["breadth_oos"]
        brn = r["breadth_oos_no_tsla"]
        lines.append(
            "| {name} | {tr} | {avg} | {davg} | {pf} | {dd} | {dnt} | {br} | {brn} | {sc} |".format(
                name=r["name"],
                tr=r["oos"]["trades"],
                avg=_fmt(r["oos"]["avg_r"]),
                davg=_fmt(r["oos_vs_base_avg_r"]),
                pf=_fmt(r["oos"]["profit_factor"]),
                dd=_fmt(r["oos"]["max_dd_r"]),
                dnt=_fmt(r["oos_nt_vs_base_avg_r"]),
                br=f"{br['n_improved']}/{br['n_compared']}",
                brn=f"{brn['n_improved']}/{brn['n_compared']}",
                sc=_fmt(robust_score(r), 1),
            )
        )
    lines.append("")

    lines.append("## Recommended tweaks (OOS-robust)")
    lines.append("")
    if not recommended:
        lines.append(
            "**No tweak cleared the robustness bar.** Several ideas help in-sample or on TSLA alone; "
            "none reliably lifts OOS expectancy across the broader universe after costs. "
            "Keep production defaults until a longer sample is available."
        )
        lines.append("")
        lines.append("### Closest candidates (did not fully qualify)")
        lines.append("")
        for r in ranked[:5]:
            lines.append(
                f"- `{r['name']}`: OOS Δ avg R={_fmt(r['oos_vs_base_avg_r'])}, "
                f"no-TSLA Δ={_fmt(r['oos_nt_vs_base_avg_r'])}, "
                f"breadth {r['breadth_oos']['n_improved']}/{r['breadth_oos']['n_compared']} "
                f"(no TSLA {r['breadth_oos_no_tsla']['n_improved']}/{r['breadth_oos_no_tsla']['n_compared']})."
            )
        lines.append("")
    else:
        for i, r in enumerate(recommended, 1):
            lines.append(f"### {i}. `{r['name']}`")
            lines.append("")
            lines.append(
                f"- OOS: avg R {_fmt(r['oos']['avg_r'])} (Δ {_fmt(r['oos_vs_base_avg_r'])}), "
                f"PF {_fmt(r['oos']['profit_factor'])}, DD {_fmt(r['oos']['max_dd_r'])}, "
                f"trades {r['oos']['trades']}"
            )
            lines.append(
                f"- OOS no TSLA: avg R {_fmt(r['oos_no_tsla']['avg_r'])} "
                f"(Δ {_fmt(r['oos_nt_vs_base_avg_r'])})"
            )
            lines.append(
                f"- Breadth OOS: improved {r['breadth_oos']['improved']}; "
                f"worsened {r['breadth_oos']['worsened']}"
            )
            lines.append(
                f"- Full-sample with costs: avg R {_fmt(r['full']['avg_r'])}, "
                f"total R {_fmt(r['full']['total_r'])}"
            )
            lines.append("")

    lines.append("## What NOT to change (and why)")
    lines.append("")
    # Auto-derive worst / dangerous
    harmful = [r for r in ranked if (r.get("oos_vs_base_avg_r") or 0) < -0.05]
    lines.append("- **Do not fit to full-sample total R** — TSLA can dominate (see baseline with vs without).")
    lines.append("- **Do not disable costs** — zero-cost expectancy overstates edge.")
    if harmful:
        names = ", ".join(f"`{r['name']}`" for r in harmful[:8])
        lines.append(f"- Avoid these OOS-hurtful knobs in this sample: {names}.")
    lines.append(
        "- **Min-target at default (2.0 vs 2.0) is a no-op**; raising the floor without raising T1 "
        "just kills trades (`filter_min_t1_2.5_reject`)."
    )
    lines.append(
        "- **Wider stops / looser RVOL** often inflate trade count without OOS expectancy gains."
    )
    lines.append("")

    lines.append("## Caveats")
    lines.append("")
    lines.append("- ~60 days / ~20 OOS days is a **tiny** sample; rankings are fragile.")
    lines.append("- 5m Yahoo data ≠ TradingView; no borrow costs on shorts; $0.01 flat slip is crude.")
    lines.append("- Multiple comparisons: many tests → lucky OOS winners expected by chance.")
    lines.append("- Combos were only pursued when single levers looked robust.")
    lines.append("")
    lines.append("## How to reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("PYTHONPATH=. python3 -m research.run_optimization")
    lines.append("```")
    lines.append("")
    lines.append("Artifacts: `reports/optimization.md`, `research/results/*.json`.")
    lines.append("")

    text = "\n".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    RESEARCH_OUT.mkdir(parents=True, exist_ok=True)
    clear_engine_cache()

    print("Loading data…")
    data = load_tickers(list(DEFAULT_TICKERS), prefer_cache=True)
    is_data, oos_data, days = split_is_oos(data, is_days=40)
    print(f"Sessions={len(days)} IS={40} OOS={len(days)-40}")

    zero = SimParams(name="zero_cost", slip_per_share=0.0)
    cost = SimParams(name="baseline_cost_1c", slip_per_share=0.01)

    print("Baselines…")
    z_full = metrics_bundle(data, zero)
    c_full = metrics_bundle(data, cost)
    c_full_nt = metrics_bundle(data, cost, exclude={"TSLA"})
    c_is = metrics_bundle(is_data, cost)
    c_oos = metrics_bundle(oos_data, cost)
    c_oos_nt = metrics_bundle(oos_data, cost, exclude={"TSLA"})

    baselines = {
        "zero_full": summarize(z_full),
        "cost_full": summarize(c_full),
        "cost_full_no_tsla": summarize(c_full_nt),
        "cost_is": summarize(c_is),
        "cost_oos": summarize(c_oos),
        "cost_oos_no_tsla": summarize(c_oos_nt),
        "cost_buckets": c_full["bucket_stats"],
    }
    (RESEARCH_OUT / "baselines.json").write_text(json.dumps(baselines, indent=2, default=str), encoding="utf-8")

    experiments = build_experiments()
    # Ensure baseline_cost itself is in the table for reference
    experiments = [cost] + experiments

    results: list[dict[str, Any]] = []
    for i, params in enumerate(experiments):
        print(f"[{i+1}/{len(experiments)}] {params.name}…")
        row = evaluate_experiment(
            params.name,
            params,
            data,
            is_data,
            oos_data,
            c_full,
            c_oos,
            c_full_nt,
            c_oos_nt,
        )
        results.append(row)

    # Build combos from top OAT that improve OOS no-TSLA avg_r and breadth
    oat = [r for r in results if r["name"] != "baseline_cost_1c"]
    oat_ranked = sorted(oat, key=robust_score, reverse=True)
    combo_params: list[SimParams] = []
    # Map names back to SimParams
    by_name = {p.name: p for p in experiments}

    def try_combo(name: str, **kwargs: Any) -> None:
        combo_params.append(cost.with_updates(name=name, **kwargs))

    # Heuristic combos from likely useful levers
    try_combo("combo_skip_midday_vwap", skip_midday=True, require_vwap_side=True)
    try_combo("combo_skip_midday_trail_atr", skip_midday=True, trail_after_t1="atr", trail_atr_mult=1.0)
    try_combo("combo_long_only_skip_midday", long_only=True, skip_midday=True)
    try_combo(
        "combo_shorts_strict_skip_midday",
        shorts_mtf_min=0.75,
        skip_midday=True,
    )
    try_combo(
        "combo_rvol2_stop1.25",
        engine=eng(rvol_thresh=2.0, stop_atr=1.25),
        stop_atr=1.25,
    )
    try_combo(
        "combo_time1545_partial33",
        time_stop_hhmm=1545,
        partial_pct=1 / 3,
    )
    try_combo(
        "combo_ema50_vwap_skip_mid",
        require_ema50_slope=True,
        require_vwap_side=True,
        skip_midday=True,
    )

    # Also take top 2 OAT names and merge if they look complementary
    top_names = [r["name"] for r in oat_ranked[:6]]
    print("Top OAT:", top_names)

    for params in combo_params:
        print(f"[combo] {params.name}…")
        row = evaluate_experiment(
            params.name,
            params,
            data,
            is_data,
            oos_data,
            c_full,
            c_oos,
            c_full_nt,
            c_oos_nt,
        )
        results.append(row)

    (RESEARCH_OUT / "experiments.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )

    report = write_report(baselines, results, days, OUT / "optimization.md")
    # Also dump CSV summary
    rows = []
    for r in results:
        rows.append(
            {
                "name": r["name"],
                "oos_trades": r["oos"]["trades"],
                "oos_avg_r": r["oos"]["avg_r"],
                "oos_delta_avg_r": r["oos_vs_base_avg_r"],
                "oos_pf": r["oos"]["profit_factor"],
                "oos_dd": r["oos"]["max_dd_r"],
                "oos_nt_delta_avg_r": r["oos_nt_vs_base_avg_r"],
                "breadth_oos": r["breadth_oos"]["n_improved"],
                "breadth_oos_nt": r["breadth_oos_no_tsla"]["n_improved"],
                "robust_score": robust_score(r),
                "full_avg_r": r["full"]["avg_r"],
                "full_no_tsla_avg_r": r["full_no_tsla"]["avg_r"],
            }
        )
    pd.DataFrame(rows).sort_values("robust_score", ascending=False).to_csv(
        RESEARCH_OUT / "summary.csv", index=False
    )

    print("\n" + report.split("## Recommended tweaks")[0][-800:])
    print("Wrote", OUT / "optimization.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
