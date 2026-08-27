"""
Visualisation helpers for the session map: palette, projection maths, and the
plotly-version shim for map traces.

Kept out of app.py so the maths is importable and testable without executing
the Streamlit script.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------------------------
# Visualisation palette
#
# Sequential single-hue blue ramp for speed (magnitude), categorical slots for
# identity, reserved status colours for data problems. On the dark surface the
# ramp is reversed so "near zero" recedes toward the background rather than
# glowing against it.
# ---------------------------------------------------------------------------

SEQ_BLUE = [
    "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
    "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]

VIZ = {
    "light": {
        "ink": "#0b0b0b",
        "muted": "#52514e",
        "path": "#9a9a94",          # recessive grey for un-highlighted traces
        "series": ["#2a78d6", "#eb6834", "#1baf7a"],  # slots 1-3: all-pairs safe
        "effort": "#1baf7a",
        "artifact": "#d03b3b",      # status: critical
        "speed_scale": SEQ_BLUE,
        "basemap": "carto-positron",
    },
    "dark": {
        "ink": "#ffffff",
        "muted": "#c3c2b7",
        "path": "#6b6b66",
        "series": ["#3987e5", "#d95926", "#199e70"],
        "effort": "#199e70",
        "artifact": "#d03b3b",
        "speed_scale": list(reversed(SEQ_BLUE)),
        "basemap": "carto-darkmatter",
    },
}

# Only three categorical slots are offered. On a map any two traces can end up
# adjacent, which is the "all pairs" case - past three hues the palette cannot
# hold colourblind separation, and twenty coloured squiggles on one pitch is
# unreadable regardless. Everything else stays recessive grey.
MAX_HIGHLIGHT = 3

# Satellite imagery is a MID-tone surface (grass reads around #46583a), not a
# near-black one, so neither end of the full ramp can recede into it: the dark
# steps disappear against grass exactly as the pale steps disappear on a white
# basemap. The imagery ramp therefore uses only the lighter half, running mid
# blue (slow, still legible) to near-white blue (fast, most prominent).
SEQ_BLUE_ON_IMAGERY = [
    "#3987e5", "#5598e7", "#6da7ec", "#86b6ef",
    "#9ec5f4", "#b7d3f6", "#cde2fb",
]

# Plotly's built-in "satellite" style is unusable for pitch-scale work: its
# global Esri imagery LAYER carries `maxzoom: 16`, and in MapLibre a layer
# stops rendering at its maxzoom rather than upscaling. Above zoom 16 the
# imagery vanishes and you get the style's near-white background — the only
# layer that continues past 16 is a Catalonia-only orthophoto service. A pitch
# auto-frames somewhere around zoom 18, so the built-in style opens blank.
#
# This is the same Esri source with no layer-level cap, so it renders at every
# zoom; the source maxzoom makes MapLibre upscale the deepest available tile
# instead of requesting tiles that do not exist.
ESRI_IMAGERY_TILES = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)

SATELLITE_STYLE = {
    "version": 8,
    "sources": {
        "esri-imagery": {
            "type": "raster",
            "tiles": [ESRI_IMAGERY_TILES],
            "tileSize": 256,
            "maxzoom": 19,
            "attribution": "Imagery © Esri, Maxar, Earthstar Geographics",
        }
    },
    "layers": [
        {
            "id": "background",
            "type": "background",
            "paint": {"background-color": "#20211d"},
        },
        {"id": "esri-imagery", "type": "raster", "source": "esri-imagery"},
    ],
}

# MapLibre/Mapbox GL tile size in CSS pixels. Zoom is defined against this,
# not the 256 px of raster slippy maps.
TILE_PX = 512.0


def theme_mode() -> str:
    """Follow the viewer's Streamlit theme where the runtime exposes it."""
    try:
        theme = st.context.theme
        if theme is not None and getattr(theme, "type", None) in ("light", "dark"):
            return theme.type
    except Exception:  # noqa: BLE001 - older runtimes, or no browser context
        pass
    return "light"


def map_trace_factory():
    """
    plotly >= 6 renders maps with MapLibre (go.Scattermap + layout.map);
    5.x used Mapbox (go.Scattermapbox + layout.mapbox). Support both.
    """
    if hasattr(go, "Scattermap"):
        return go.Scattermap, "map"
    return go.Scattermapbox, "mapbox"


def gps_fixes(trace: pd.DataFrame) -> pd.DataFrame:
    """Samples with a usable satellite fix. Drops NaN and null-island rows."""
    if trace.empty or not {"lat", "long"} <= set(trace.columns):
        return pd.DataFrame()
    out = trace.copy()
    lat = pd.to_numeric(out["lat"], errors="coerce")
    lon = pd.to_numeric(out["long"], errors="coerce")
    ok = (
        lat.notna() & lon.notna()
        & lat.between(-90, 90) & lon.between(-180, 180)
        & ~((lat.abs() < 1e-6) & (lon.abs() < 1e-6))
    )
    out["lat"], out["long"] = lat, lon
    return out.loc[ok]


def view_for_bounds(lat: pd.Series, lon: pd.Series,
                    width_px: int = 760, height_px: int = 520,
                    quantile: float | None = None) -> dict:
    """
    Centre and web-Mercator zoom that fit the trace with ~35% padding.

    MapLibre (and Mapbox GL before it) defines zoom against **512 px** tiles,
    not the 256 px of raster slippy maps — so the world is 512 * 2^z pixels
    wide for 360 deg of longitude. Using 256 overshoots by exactly one zoom
    level and runs the trace off all four edges. A latitude span compresses by
    cos(lat) in the same projection, so each axis implies its own zoom and the
    tighter one wins.
    """
    if quantile is not None:
        # A single teleported fix can sit hundreds of metres away and drag the
        # frame out until the pitch is a postage stamp. Framing on a quantile
        # keeps the actual playing area filling the view; the outlier is still
        # plotted, just outside the initial viewport.
        lo, hi = 1.0 - quantile, quantile
        lat0, lat1 = float(lat.quantile(lo)), float(lat.quantile(hi))
        lon0, lon1 = float(lon.quantile(lo)), float(lon.quantile(hi))
    else:
        lat0, lat1 = float(lat.min()), float(lat.max())
        lon0, lon1 = float(lon.min()), float(lon.max())
    centre_lat, centre_lon = (lat0 + lat1) / 2, (lon0 + lon1) / 2

    span_lat = max(lat1 - lat0, 1e-5) * 1.35
    span_lon = max(lon1 - lon0, 1e-5) * 1.35
    cos_lat = max(math.cos(math.radians(centre_lat)), 1e-6)

    z_lon = math.log2(width_px * 360.0 / (TILE_PX * span_lon))
    z_lat = math.log2(height_px * 360.0 * cos_lat / (TILE_PX * span_lat))
    zoom = max(1.0, min(19.0, min(z_lon, z_lat)))
    return {"lat": centre_lat, "lon": centre_lon, "zoom": zoom}


def span_metres(lat: pd.Series, lon: pd.Series) -> tuple:
    """Rough ground size of the covered area, for a sanity check on the venue."""
    centre_lat = float((lat.min() + lat.max()) / 2)
    height = (float(lat.max()) - float(lat.min())) * 110_540
    width = (float(lon.max()) - float(lon.min())) * 111_320 * math.cos(
        math.radians(centre_lat)
    )
    return round(width), round(height)


def stride_for(n: int, budget: int = 12_000) -> int:
    """Thin a 10 Hz trace to something a map can draw without choking."""
    return max(1, int(np.ceil(n / budget)))


def locate_flags(points: pd.DataFrame, trace: pd.DataFrame,
                 index_col: str, time_col: str | None = None) -> pd.DataFrame:
    """
    Attach lat/long to flagged samples by their position in the stream.

    Everything the caller needs is copied on BEFORE the no-fix rows are
    dropped. A flagged sample can easily have no valid fix — that is often
    exactly why it was flagged — so the result is shorter than the input and
    positional alignment back to `points` is not safe.
    """
    if points.empty or trace.empty or index_col not in points.columns:
        return pd.DataFrame()
    if not {"lat", "long"} <= set(trace.columns):
        return pd.DataFrame()

    positions = trace.set_index("sample_index")[["lat", "long", "v_kmh"]]
    joined = positions.reindex(points[index_col].astype(int).values)
    joined = joined.reset_index(drop=True)

    src = points.reset_index(drop=True)
    joined["label"] = src.get(
        "artifact_reason", pd.Series(["effort peak"] * len(src))
    )
    if time_col and time_col in src.columns:
        joined["flag_t"] = pd.to_numeric(src[time_col], errors="coerce")
    return gps_fixes(joined)



# ---------------------------------------------------------------------------
# Replay: resampling and payload encoding
# ---------------------------------------------------------------------------

# Full eight categorical slots. In the replay every dot carries a visible name
# chip, so identity is never colour-alone and the palette's three-slot
# all-pairs cap (which assumes colour is the only channel) does not bind. Six
# movers is the practical ceiling for reading a map anyway.
REPLAY_COLOURS = [
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100",
    "#e87ba4", "#008300", "#4a3aa7", "#e34948",
]
MAX_REPLAY_ATHLETES = 6

# The replay runs MapLibre directly rather than through plotly, so the muted
# basemaps need their real style URLs instead of plotly's shorthand names.
CARTO_STYLE_URLS = {
    "carto-positron": "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    "carto-darkmatter":
        "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
}


def resample_track(
    fixes: pd.DataFrame,
    hz: float = 5.0,
    t_start: float | None = None,
    t_end: float | None = None,
    gap_s: float = 1.0,
) -> dict:
    """
    Put one athlete's fixes on a uniform time grid so the browser can index
    straight into the arrays instead of searching.

    Interpolating over a GPS dropout would draw a straight line across the
    pitch and read as real movement, so any grid point whose nearest real
    samples are more than `gap_s` apart is emitted as None and the replay
    simply hides that athlete for the duration.
    """
    if fixes.empty:
        return {"t0": 0.0, "dt": 1.0 / hz, "lat": [], "lon": [], "v": []}

    src_t = fixes["t"].to_numpy(dtype=float)
    t0 = float(src_t[0]) if t_start is None else float(t_start)
    t1 = float(src_t[-1]) if t_end is None else float(t_end)
    dt = 1.0 / float(hz)
    n = max(1, int(math.floor((t1 - t0) / dt)) + 1)
    grid = t0 + np.arange(n) * dt

    lat = np.interp(grid, src_t, fixes["lat"].to_numpy(dtype=float))
    lon = np.interp(grid, src_t, fixes["long"].to_numpy(dtype=float))
    vel = np.interp(grid, src_t, fixes["v_kmh"].to_numpy(dtype=float))

    # Blank the grid points that fall inside a dropout, and anything outside
    # the athlete's own recording window (they may have started late).
    right = np.searchsorted(src_t, grid, side="left").clip(0, len(src_t) - 1)
    left = (right - 1).clip(0, len(src_t) - 1)
    straddle = src_t[right] - src_t[left]
    blank = (straddle > gap_s) | (grid < src_t[0] - dt) | (grid > src_t[-1] + dt)

    return {
        "t0": t0,
        "dt": dt,
        "lat": np.where(blank, np.nan, lat),
        "lon": np.where(blank, np.nan, lon),
        "v": np.where(blank, np.nan, vel),
    }


def encode_track(track: dict, base_lat: float, base_lon: float) -> dict:
    """
    Shrink a resampled track for the browser payload.

    Coordinates go over as integer micro-degree offsets from a shared origin
    (~0.11 m resolution) and speed as tenths of a km/h. That is roughly a
    third the bytes of full-precision floats, which matters when six athletes
    of a 90-minute session are embedded in the page. None marks a dropout.
    """
    def ints(values, scale, offset=0.0):
        out = []
        for value in values:
            out.append(None if value != value  # NaN
                       else int(round((float(value) - offset) * scale)))
        return out

    return {
        "t0": round(float(track["t0"]), 2),
        "dt": round(float(track["dt"]), 4),
        "lat": ints(track["lat"], 1e6, base_lat),
        "lon": ints(track["lon"], 1e6, base_lon),
        "v": ints(track["v"], 10.0),
    }


def replay_stride_hz(n_athletes: int, duration_s: float,
                     budget_points: int = 60_000) -> float:
    """
    Playback rate that keeps the embedded payload sane.

    10 Hz is far more than playback needs — the component interpolates between
    samples anyway — so trade rate for payload size once a session gets long
    or crowded. Never below 2 Hz, never above 10.
    """
    if duration_s <= 0 or n_athletes <= 0:
        return 5.0
    per_athlete = max(1, budget_points // max(1, n_athletes))
    hz = per_athlete / duration_s
    return float(min(10.0, max(2.0, round(hz, 1))))
