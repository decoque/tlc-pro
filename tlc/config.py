from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class EngineConfig:
    """Parameters matching every Pine Script input (same defaults)."""

    # Indicators
    ema5_len: int = 5
    ema10_len: int = 10
    ema20_len: int = 20
    ema50_len: int = 50
    rsi_len: int = 14
    atr_len: int = 14

    # Setup rules
    rvol_thresh: float = 1.5
    atr_exceed: float = 0.10
    retest_tol: float = 0.25
    retest_bars: int = 8
    mtf_min: float = 0.60
    use_mtf: bool = True

    # Options filters
    use_atr_expansion: bool = True
    atr_expansion_bars: int = 5
    use_tod_filter: bool = True
    open_exclude_min: int = 15
    close_exclude_min: int = 30
    min_t1_atr: float = 2.0
    use_min_target: bool = True
    options_mtf_boost: bool = False

    # Risk levels
    stop_atr: float = 1.5
    t1_atr: float = 2.0
    t2_atr: float = 3.5

    # --- Optional research levels (ALL default-off; production unchanged) ---
    # Opening-range breakout levels added as extra breakout/retest levels.
    use_orb: bool = False
    orb_minutes: int = 15  # 15 -> 9:30-9:45 range, 30 -> 9:30-10:00 range
    # Prior-day high/low emphasis: "off" | "extra" (PDH/PDL added and preferred
    # over other levels when several qualify) | "only" (only PDH/PDL breaks count)
    pdhl_mode: str = "off"
    # Block shorts that run into an UNBROKEN prior-day low (price above PDL by
    # <= pdhl_block_atr ATR) and longs into an unbroken prior-day high.
    pdhl_block: bool = False
    pdhl_block_atr: float = 0.5

    # Visibility (kept for Pine parity; unused by engine math)
    show_emas: bool = True
    show_vwap: bool = True
    show_pivots: bool = True
    show_levels: bool = True

    # Pivot left/right (Pine ta.pivothigh/low fixed at 3,3)
    pivot_left: int = 3
    pivot_right: int = 3

    # Session (America/New_York RTH)
    session_open_min: int = 9 * 60 + 30
    session_close_min: int = 16 * 60
    timezone: str = "America/New_York"

    def effective_mtf(self) -> float:
        return 0.75 if self.options_mtf_boost else self.mtf_min

    def target_ok(self) -> bool:
        return (not self.use_min_target) or (self.t1_atr >= self.min_t1_atr)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "EngineConfig":
        if not data:
            return cls()
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})
