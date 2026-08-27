"""
Velocity spike detection for Catapult 10 Hz sensor streams.

Three independent detectors, all run on the same prepared frame:

1. Threshold efforts   - contiguous runs above a speed line (default 35 km/h).
2. GPS/LPS artifacts   - implausible sample-to-sample acceleration, or an
                         isolated spike unsupported by its neighbours. These
                         are bad data, not efforts.
3. Statistical outliers- robust z-score against the athlete's own moving
                         samples in that session.

Everything is vectorised over pandas; no per-sample Python loops except the
effort-grouping pass, which walks only the flagged samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

MS_TO_KMH = 3.6
KMH_TO_MS = 1 / 3.6


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@dataclass
class SpikeSettings:
    # detector 1
    threshold_kmh: float = 35.0
    min_effort_samples: int = 1          # 1 = never hide a sample over the line
    bridge_gap_s: float = 0.3            # merge efforts separated by <= this

    # detector 2
    accel_limit_ms2: float = 12.0        # human sprint accel tops out ~10-11
    decel_limit_ms2: float = 15.0        # decel can legitimately exceed accel
    isolation_delta_kmh: float = 8.0     # peak vs local median, single-sample
    isolation_window: int = 11           # samples in the local median window
    artifact_floor_kmh: float = 20.0     # ignore artifact maths below this
    pq_floor: Optional[float] = None     # positional quality %, if present
    hdop_ceiling: Optional[float] = None # GPS HDOP, if present

    # detector 3
    z_threshold: float = 5.0
    moving_floor_ms: float = 2.0         # exclude standing samples from stats

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class AthleteResult:
    meta: Dict[str, object] = field(default_factory=dict)
    efforts: pd.DataFrame = field(default_factory=pd.DataFrame)
    artifacts: pd.DataFrame = field(default_factory=pd.DataFrame)
    outliers: pd.DataFrame = field(default_factory=pd.DataFrame)
    trace: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: Dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------


def build_time_axis(df: pd.DataFrame) -> pd.Series:
    """
    Seconds-resolution timeline for the stream.

    Catapult 10 Hz samples carry `ts` (unix seconds) and `cs` (hundredths of a
    second within that second). Either may be missing depending on tenant and
    stream type, so fall back progressively and finally to a synthetic 10 Hz
    index so downstream maths never divides by a zero dt.
    """
    n = len(df)
    if "ts" in df.columns:
        ts = pd.to_numeric(df["ts"], errors="coerce")
        if ts.notna().any():
            cs = (
                pd.to_numeric(df["cs"], errors="coerce").fillna(0.0)
                if "cs" in df.columns
                else pd.Series(np.zeros(n), index=df.index)
            )
            # cs is 0..99 hundredths; some exports use 0..9 tenths.
            scale = 100.0 if cs.max() > 9 else 10.0
            return ts.ffill().bfill() + cs / scale
    for col in ("time", "timestamp", "elapsed"):
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().any():
                return values.ffill().bfill()
    return pd.Series(np.arange(n) / 10.0, index=df.index)


def prepare(
    df: pd.DataFrame,
    velocity_col: str,
    units: str = "m/s",
) -> pd.DataFrame:
    """
    Add the derived columns every detector needs: t, v_ms, v_kmh, dt and the
    implied acceleration between consecutive samples.
    """
    if df.empty or velocity_col not in df.columns:
        return pd.DataFrame()

    out = df.copy()
    out["t"] = build_time_axis(out)
    out = out.sort_values("t", kind="stable").reset_index(drop=True)

    raw = pd.to_numeric(out[velocity_col], errors="coerce")
    out["v_ms"] = raw * KMH_TO_MS if units == "km/h" else raw
    out["v_kmh"] = out["v_ms"] * MS_TO_KMH

    dt = out["t"].diff()
    # A 10 Hz stream should step 0.1 s; guard against duplicate or bad stamps.
    dt = dt.where(dt > 0).fillna(0.1).clip(lower=0.01, upper=5.0)
    out["dt"] = dt
    out["dv_ms"] = out["v_ms"].diff().fillna(0.0)
    out["accel_implied"] = out["dv_ms"] / out["dt"]

    out["sample_index"] = np.arange(len(out))
    return out


# ---------------------------------------------------------------------------
# Detector 1 - threshold efforts
# ---------------------------------------------------------------------------


def threshold_efforts(df: pd.DataFrame, settings: SpikeSettings) -> pd.DataFrame:
    """Contiguous runs above the speed line, one row per effort."""
    if df.empty:
        return pd.DataFrame()

    above = df["v_kmh"] > settings.threshold_kmh
    if not above.any():
        return pd.DataFrame()

    flagged = df.loc[above]
    # New effort whenever the time gap to the previous flagged sample exceeds
    # the bridge tolerance.
    gap = flagged["t"].diff()
    effort_id = (gap.isna() | (gap > settings.bridge_gap_s)).cumsum()

    rows: List[dict] = []
    for eid, group in flagged.groupby(effort_id):
        if len(group) < settings.min_effort_samples:
            continue
        first, last = group.iloc[0], group.loc[group.index[-1]]
        peak = group.loc[group["v_kmh"].idxmax()]
        duration = float(last["t"] - first["t"]) + float(first["dt"])
        row = {
            "effort": int(eid),
            "start_t": float(first["t"]),
            "end_t": float(last["t"]),
            "duration_s": round(duration, 2),
            "samples": int(len(group)),
            "peak_kmh": round(float(peak["v_kmh"]), 2),
            "peak_ms": round(float(peak["v_ms"]), 3),
            "mean_kmh": round(float(group["v_kmh"].mean()), 2),
            "peak_t": float(peak["t"]),
            "peak_sample_index": int(peak["sample_index"]),
            "max_accel_ms2": round(float(group["accel_implied"].max()), 2),
        }
        if "o" in group.columns:
            odo = pd.to_numeric(group["o"], errors="coerce").dropna()
            if len(odo) > 1:
                row["distance_m"] = round(float(odo.iloc[-1] - odo.iloc[0]), 1)
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Detector 2 - GPS / LPS artifacts
# ---------------------------------------------------------------------------


def artifact_flags(df: pd.DataFrame, settings: SpikeSettings) -> pd.DataFrame:
    """
    Samples that are physically implausible and therefore probably bad data.

    Two independent tests, plus optional signal-quality corroboration:
      - implied acceleration outside human limits
      - a peak far above the local median, i.e. a one-off jump the surrounding
        samples do not support
    """
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    floor_ms = settings.artifact_floor_kmh * KMH_TO_MS

    accel_bad = work["accel_implied"] > settings.accel_limit_ms2
    decel_bad = work["accel_implied"] < -settings.decel_limit_ms2

    window = max(3, int(settings.isolation_window) | 1)  # force odd
    local_median = (
        work["v_kmh"].rolling(window, center=True, min_periods=3).median()
    )
    work["local_median_kmh"] = local_median
    work["excess_over_local_kmh"] = work["v_kmh"] - local_median
    isolated = (
        (work["excess_over_local_kmh"] > settings.isolation_delta_kmh)
        & (work["v_ms"] >= floor_ms)
    )

    reasons = []
    for a, d, i in zip(accel_bad, decel_bad, isolated):
        parts = []
        if a:
            parts.append("accel > limit")
        if d:
            parts.append("decel > limit")
        if i:
            parts.append("isolated spike")
        reasons.append(", ".join(parts))
    work["artifact_reason"] = reasons

    mask = (accel_bad | decel_bad | isolated) & (work["v_ms"] >= floor_ms * 0.5)

    # Optional corroboration from signal quality columns, when present.
    if settings.pq_floor is not None and "pq" in work.columns:
        pq = pd.to_numeric(work["pq"], errors="coerce")
        poor = pq < settings.pq_floor
        work.loc[poor & mask, "artifact_reason"] += "; low positional quality"
    if settings.hdop_ceiling is not None and "hdop" in work.columns:
        hdop = pd.to_numeric(work["hdop"], errors="coerce")
        poor = hdop > settings.hdop_ceiling
        work.loc[poor & mask, "artifact_reason"] += "; high HDOP"

    cols = [
        "sample_index", "t", "v_kmh", "v_ms", "accel_implied",
        "local_median_kmh", "excess_over_local_kmh", "artifact_reason",
    ]
    for extra in ("pq", "hdop", "ref", "lat", "long", "x", "y"):
        if extra in work.columns:
            cols.append(extra)

    out = work.loc[mask, [c for c in cols if c in work.columns]].copy()
    return out.round(3).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Detector 3 - statistical outliers
# ---------------------------------------------------------------------------


def statistical_outliers(df: pd.DataFrame, settings: SpikeSettings) -> pd.DataFrame:
    """
    Robust z-score outliers against the athlete's own moving samples.

    Median/MAD rather than mean/SD: a handful of huge spikes would inflate an
    SD enough to hide themselves. Standing samples are excluded or the
    distribution collapses around zero and every stride looks extreme.
    """
    if df.empty:
        return pd.DataFrame()

    moving = df.loc[df["v_ms"] >= settings.moving_floor_ms]
    if len(moving) < 50:
        return pd.DataFrame()

    median = float(moving["v_ms"].median())
    mad = float((moving["v_ms"] - median).abs().median())
    if mad <= 0:
        return pd.DataFrame()

    scale = mad / 0.6745  # MAD -> sigma equivalent for a normal distribution
    work = moving.copy()
    work["robust_z"] = (work["v_ms"] - median) / scale
    hits = work.loc[work["robust_z"] > settings.z_threshold].copy()
    if hits.empty:
        return pd.DataFrame()

    hits["session_median_kmh"] = round(median * MS_TO_KMH, 2)
    cols = [
        "sample_index", "t", "v_kmh", "v_ms", "robust_z",
        "session_median_kmh", "accel_implied",
    ]
    return hits[[c for c in cols if c in hits.columns]].round(3).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def analyse_stream(
    df: pd.DataFrame,
    velocity_col: str,
    units: str,
    settings: SpikeSettings,
    meta: Optional[dict] = None,
) -> AthleteResult:
    """Run all three detectors over one athlete's stream in one activity."""
    meta = dict(meta or {})
    prepared = prepare(df, velocity_col, units)
    if prepared.empty:
        return AthleteResult(meta=meta, summary={**meta, "samples": 0})

    efforts = threshold_efforts(prepared, settings)
    artifacts = artifact_flags(prepared, settings)
    outliers = statistical_outliers(prepared, settings)

    suspect_idx = set()
    if not artifacts.empty:
        suspect_idx = set(artifacts["sample_index"].astype(int))
    clean = prepared.loc[~prepared["sample_index"].isin(suspect_idx)]

    peak_kmh = float(prepared["v_kmh"].max())
    clean_peak = float(clean["v_kmh"].max()) if not clean.empty else float("nan")

    # Efforts whose own peak sample is not flagged as an artifact are the ones
    # worth reviewing as real running.
    if efforts.empty:
        credible = 0
    else:
        peak_times = set(np.round(artifacts["t"].values, 3)) if not artifacts.empty else set()
        credible = int(
            sum(round(t, 3) not in peak_times for t in efforts["peak_t"].values)
        )

    summary = {
        **meta,
        "samples": int(len(prepared)),
        "duration_min": round(
            float(prepared["t"].iloc[-1] - prepared["t"].iloc[0]) / 60.0, 1
        ),
        "peak_kmh": round(peak_kmh, 2),
        "clean_peak_kmh": round(clean_peak, 2) if clean_peak == clean_peak else None,
        "efforts_over_threshold": int(len(efforts)),
        "credible_efforts": credible,
        "artifact_samples": int(len(artifacts)),
        "stat_outlier_samples": int(len(outliers)),
        "over_threshold": bool(peak_kmh > settings.threshold_kmh),
    }

    for frame in (efforts, artifacts, outliers):
        for key, value in meta.items():
            if not frame.empty:
                frame[key] = value

    return AthleteResult(
        meta=meta,
        efforts=efforts,
        artifacts=artifacts,
        outliers=outliers,
        trace=prepared,
        summary=summary,
    )


def front_columns(df: pd.DataFrame, first: List[str]) -> pd.DataFrame:
    """Reorder so identifying columns (activity, device, athlete) lead."""
    if df.empty:
        return df
    lead = [c for c in first if c in df.columns]
    rest = [c for c in df.columns if c not in lead]
    return df[lead + rest]
