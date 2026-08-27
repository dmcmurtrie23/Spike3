"""
Catapult 10 Hz Velocity Spike Finder
====================================

Scans Catapult OpenField 10 Hz sensor streams across a date range and reports
every velocity spike, tagged with the activity and the device number it came
from.

Run:  streamlit run app.py
"""

from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from catapult_api import (
    REGIONS,
    CatapultClient,
    CatapultError,
    activity_label,
    detect_velocity_units,
    filter_activities_by_date,
    peak_memory_mb,
    pick_velocity_column,
    stream_completed,
)
from spike_detect import (
    SpikeSettings,
    analyse_stream,
    front_columns,
)
from replay import build_replay_html
from viz import (
    CARTO_STYLE_URLS,
    MAX_REPLAY_ATHLETES,
    REPLAY_COLOURS,
    SATELLITE_STYLE,
    SEQ_BLUE_ON_IMAGERY,
    MAX_HIGHLIGHT,
    VIZ,
    gps_fixes,
    locate_flags,
    map_trace_factory,
    span_metres,
    encode_track,
    replay_stride_hz,
    resample_track,
    stride_for,
    theme_mode,
    view_for_bounds,
)

TZ = "Australia/Melbourne"
ID_COLS = ["activity_name", "activity_start", "athlete", "device_id", "jersey", "stream_type"]

st.set_page_config(
    page_title="Catapult Velocity Spike Finder",
    page_icon="🏃",
    layout="wide",
)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

for key, default in {
    "activities": None,
    "results": None,
    "traces": {},
    "scan_log": [],
    "units_used": None,
    "velocity_col_used": None,
}.items():
    st.session_state.setdefault(key, default)


def get_client(token: str, region: str) -> CatapultClient:
    return CatapultClient(token=token, base_url=REGIONS[region])


def activity_options(summary: pd.DataFrame) -> List[str]:
    """
    Activity names, newest first.

    The summary is built in thread-completion order, so taking distinct names
    off it directly gives a dropdown whose order changes between scans of the
    same data. activity_start is "YYYY-MM-DD HH:MM", which sorts
    chronologically as text.
    """
    if summary.empty:
        return []
    ordered = summary.drop_duplicates("activity_name")
    if "activity_start" in ordered.columns:
        ordered = ordered.sort_values("activity_start", ascending=False)
    return ordered["activity_name"].tolist()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def secret(name: str, default: str = "") -> str:
    """
    Read an optional Streamlit secret.

    st.secrets raises rather than returning empty when no secrets file exists,
    which is the normal case when running locally, so this stays quiet.
    """
    try:
        return str(st.secrets.get(name, default))
    except Exception:  # noqa: BLE001 - no secrets configured
        return default


with st.sidebar:
    st.header("Connection")
    preset_token = secret("CATAPULT_TOKEN")
    token = st.text_input(
        "API token",
        type="password",
        value=preset_token,
        help="OpenField Cloud API token. Sent only to the Catapult host you pick "
             "below. On Streamlit Cloud it can be preloaded from a "
             "CATAPULT_TOKEN secret — see the README before you do that on a "
             "public app.",
    )
    if preset_token:
        st.caption("Token loaded from app secrets.")
    regions = list(REGIONS.keys())
    preset_region = secret("CATAPULT_REGION")
    region = st.selectbox(
        "Region", regions,
        index=regions.index(preset_region) if preset_region in regions else 0,
    )

    st.divider()
    st.header("Date range")
    today = dt.date.today()
    default_start = today - dt.timedelta(days=7)
    date_range = st.date_input(
        "Activities starting between",
        value=(default_start, today),
        max_value=today + dt.timedelta(days=1),
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = end_date = date_range if isinstance(date_range, dt.date) else today

    st.divider()
    st.header("Speed line")
    threshold_kmh = st.number_input(
        "Flag anything over (km/h)", min_value=5.0, max_value=60.0, value=35.0, step=0.5
    )
    min_effort_samples = st.slider(
        "Minimum samples above the line", 1, 20, 1,
        help="1 means nothing over the line is ever hidden — including single-sample "
             "spikes, which are usually positioning errors but are still reported "
             "(and cross-checked by the artifact detector). Raise to 2+ (0.2 s at "
             "10 Hz) to see only sustained running.",
    )
    bridge_gap_s = st.slider(
        "Merge efforts separated by less than (s)", 0.0, 2.0, 0.3, 0.1
    )

    st.divider()
    st.header("Artifact detection")
    accel_limit = st.slider(
        "Implausible acceleration above (m/s²)", 5.0, 30.0, 12.0, 0.5,
        help="Elite sprint acceleration peaks near 10-11 m/s². Anything higher between "
             "two 10 Hz samples is almost certainly a positioning error.",
    )
    decel_limit = st.slider("Implausible deceleration below -(m/s²)", 5.0, 40.0, 15.0, 0.5)
    isolation_delta = st.slider(
        "Isolated spike: km/h above local median", 2.0, 30.0, 8.0, 0.5
    )
    isolation_window = st.slider("Local median window (samples)", 5, 31, 11, 2)

    st.divider()
    st.header("Statistical outliers")
    z_threshold = st.slider("Robust z-score above", 2.0, 12.0, 5.0, 0.25)
    moving_floor = st.slider("Ignore samples below (m/s)", 0.0, 5.0, 2.0, 0.25)

    st.divider()
    st.header("Fetching")
    velocity_pref = st.radio(
        "Velocity field", ["v (smoothed)", "rv (raw)"], index=0, horizontal=True,
        help="Catapult reports both. Raw velocity shows spikes the smoothed "
             "channel has already filtered out.",
    )
    units_mode = st.radio("Units in payload", ["Auto-detect", "m/s", "km/h"], index=0)
    workers = st.slider("Parallel requests", 1, 12, 4)
    max_athletes = st.number_input(
        "Max athletes per activity (0 = all)", min_value=0, max_value=100, value=0
    )
    keep_traces = st.checkbox(
        "Keep traces for chart / map / replay", value=True,
        help="Holding every 10 Hz stream in memory is what powers the trace, "
             "map and replay tabs — roughly 1.5 MB per athlete per activity. "
             "On a memory-capped host (Streamlit Community Cloud gives you "
             "about 1 GB) a big squad-wide scan can exhaust that and the app "
             "is killed mid-scan. Turn this off and the tables, leaderboard "
             "and CSVs still work; only the visual tabs go quiet.",
    )

settings = SpikeSettings(
    threshold_kmh=threshold_kmh,
    min_effort_samples=min_effort_samples,
    bridge_gap_s=bridge_gap_s,
    accel_limit_ms2=accel_limit,
    decel_limit_ms2=decel_limit,
    isolation_delta_kmh=isolation_delta,
    isolation_window=isolation_window,
    z_threshold=z_threshold,
    moving_floor_ms=moving_floor,
)
prefer_raw = velocity_pref.startswith("rv")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("Catapult 10 Hz Velocity Spike Finder")
st.caption(
    f"Every sample over **{threshold_kmh:g} km/h**, plus implausible-acceleration "
    "artifacts and session outliers — each tagged with its activity and device number."
)

if not token:
    st.info(
        "Paste your OpenField API token in the sidebar to begin. "
        "It is held in this session only and is never written to disk."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Step 1 - activities
# ---------------------------------------------------------------------------

st.subheader("1. Activities in range")

col_a, col_b = st.columns([1, 3])
with col_a:
    if st.button("Load activities", type="primary", width="stretch"):
        try:
            with st.spinner("Fetching activity list…"):
                st.session_state["activities"] = get_client(token, region).activities()
            st.session_state["results"] = None
        except CatapultError as exc:
            st.error(str(exc))
            st.session_state["activities"] = None

activities = st.session_state["activities"]
if activities is None:
    st.stop()
if activities.empty:
    st.warning("The token returned no activities.")
    st.stop()

in_range = filter_activities_by_date(activities, start_date, end_date, TZ)
with col_b:
    st.metric(
        "Activities found",
        f"{len(in_range)} in range",
        delta=f"{len(activities)} visible to this token",
        delta_color="off",
    )

if in_range.empty:
    st.warning(
        f"No activities started between {start_date} and {end_date}. "
        "Widen the date range in the sidebar."
    )
    st.stop()

in_range = in_range.copy()
in_range["label"] = in_range.apply(lambda r: activity_label(r, TZ), axis=1)

preview_cols = [c for c in ["label", "athlete_count", "periods", "owner", "tags"]
                if c in in_range.columns]
st.dataframe(in_range[preview_cols], width="stretch", hide_index=True)

chosen_labels = st.multiselect(
    "Activities to scan",
    options=list(in_range["label"]),
    default=list(in_range["label"]),
    help="10 Hz pulls are heavy — one request per athlete per activity. "
         "Trim this list if a scan is taking too long.",
)
selected = in_range[in_range["label"].isin(chosen_labels)]


# ---------------------------------------------------------------------------
# Step 2 - scan
# ---------------------------------------------------------------------------

st.subheader("2. Scan for spikes")

est_requests = int(selected.get("athlete_count", pd.Series(dtype=float)).fillna(20).sum()) \
    if "athlete_count" in selected.columns else len(selected) * 20
st.caption(
    f"{len(selected)} activities selected — roughly {est_requests} sensor requests "
    f"at {workers} in parallel."
)

run_scan = st.button("Run scan", type="primary", disabled=selected.empty)

if run_scan:
    client = get_client(token, region)
    progress = st.progress(0.0, text="Starting…")
    log: List[str] = []
    summaries: List[dict] = []
    all_efforts: List[pd.DataFrame] = []
    all_artifacts: List[pd.DataFrame] = []
    all_outliers: List[pd.DataFrame] = []
    traces: Dict[str, pd.DataFrame] = {}
    units_used: Optional[str] = None
    vcol_used: Optional[str] = None

    # Build the full (activity, athlete) work list first so the progress bar
    # reflects real work rather than activity count.
    jobs: List[dict] = []
    for _, act in selected.iterrows():
        act_id = act.get("id") or act.get("activity_id")
        try:
            athletes = client.athletes_in_activity(act_id)
        except CatapultError as exc:
            log.append(f"⚠️ {act['label']}: could not list athletes — {exc}")
            continue
        if athletes.empty:
            log.append(f"• {act['label']}: no athletes recorded.")
            continue
        if max_athletes:
            athletes = athletes.head(int(max_athletes))
        for _, ath in athletes.iterrows():
            name = " ".join(
                str(ath.get(k, "")).strip()
                for k in ("first_name", "last_name")
            ).strip() or str(ath.get("id", ""))[:8]
            jobs.append(
                {
                    "activity_id": act_id,
                    "activity_name": act.get("name") or act["label"],
                    "activity_start": act["label"].split("  -  ")[0],
                    "athlete_id": ath.get("id") or ath.get("athlete_id"),
                    "athlete": name,
                    "jersey": ath.get("jersey"),
                    "device_id_listed": ath.get("device_id"),
                }
            )

    if not jobs:
        progress.empty()
        st.error("No athlete streams to fetch. " + (" ".join(log) if log else ""))
        st.stop()

    def fetch(job: dict):
        frame = client.sensor(job["activity_id"], job["athlete_id"])
        return job, frame

    done = 0
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        # stream_completed releases each fetched frame once this loop moves on.
        # Holding them all - which the obvious as_completed(futures) pattern
        # does - is gigabytes across a squad-wide scan and gets the process
        # killed with no traceback.
        for job, fetched, error in stream_completed(pool, jobs, fetch):
            done += 1
            progress.progress(
                done / len(jobs),
                text=f"{done}/{len(jobs)} — {job['athlete']} in {job['activity_name']}",
            )
            if error is not None:
                log.append(
                    f"⚠️ {job['athlete']} / {job['activity_name']}: {error}"
                )
                continue
            job, frame = fetched
            del fetched

            if frame.empty:
                log.append(f"• {job['athlete']} / {job['activity_name']}: no 10 Hz samples.")
                continue

            vcol = pick_velocity_column(frame, prefer_raw=prefer_raw)
            if vcol is None:
                log.append(
                    f"⚠️ {job['athlete']} / {job['activity_name']}: no velocity column "
                    f"(got {list(frame.columns)[:12]})."
                )
                continue
            vcol_used = vcol
            units = (
                detect_velocity_units(frame[vcol])
                if units_mode == "Auto-detect"
                else units_mode
            )
            units_used = units

            for stream, chunk in frame.groupby(
                frame["stream_type"].fillna("unknown")
                if "stream_type" in frame.columns
                else pd.Series(["unknown"] * len(frame), index=frame.index)
            ):
                device = chunk["device_id"].dropna()
                meta = {
                    "activity_name": job["activity_name"],
                    "activity_start": job["activity_start"],
                    "activity_id": job["activity_id"],
                    "athlete": job["athlete"],
                    "athlete_id": job["athlete_id"],
                    "jersey": job["jersey"],
                    "device_id": (device.iloc[0] if not device.empty
                                  else job["device_id_listed"]),
                    "stream_type": stream,
                }
                result = analyse_stream(chunk, vcol, units, settings, meta)
                if result.summary.get("samples", 0) == 0:
                    continue
                summaries.append(result.summary)
                if not result.efforts.empty:
                    all_efforts.append(result.efforts)
                if not result.artifacts.empty:
                    all_artifacts.append(result.artifacts)
                if not result.outliers.empty:
                    all_outliers.append(result.outliers)

                key = f"{job['activity_id']}|{job['athlete_id']}|{stream}"
                if not keep_traces:
                    continue
                keep = ["t", "v_kmh", "accel_implied", "sample_index"]
                # Position columns for the map tab: lat/long for GPS,
                # x/y local pitch coordinates for LPS.
                keep += [c for c in ("lat", "long", "x", "y")
                         if c in result.trace.columns]
                trace = result.trace[keep].copy()
                casts = {"v_kmh": "float32", "accel_implied": "float32"}
                for col in ("x", "y"):
                    if col in trace.columns:
                        casts[col] = "float32"
                # lat/long stay float64 - float32 costs ~1 m of precision,
                # which is visible on a pitch-sized trace.
                traces[key] = trace.astype(casts)

            del frame

    progress.empty()
    peak = peak_memory_mb()
    if peak:
        log.append(f"Peak memory during this scan: {peak:.0f} MB.")
    st.session_state["results"] = {
        "summary": pd.DataFrame(summaries),
        "efforts": pd.concat(all_efforts, ignore_index=True) if all_efforts else pd.DataFrame(),
        "artifacts": pd.concat(all_artifacts, ignore_index=True) if all_artifacts else pd.DataFrame(),
        "outliers": pd.concat(all_outliers, ignore_index=True) if all_outliers else pd.DataFrame(),
        "threshold": threshold_kmh,
    }
    st.session_state["traces"] = traces
    st.session_state["scan_log"] = log
    st.session_state["units_used"] = units_used
    st.session_state["velocity_col_used"] = vcol_used


# ---------------------------------------------------------------------------
# Step 3 - results
# ---------------------------------------------------------------------------

results = st.session_state["results"]
if results is None:
    st.stop()

summary = results["summary"]
efforts = results["efforts"]
artifacts = results["artifacts"]
outliers = results["outliers"]
threshold = results["threshold"]

if st.session_state["scan_log"]:
    with st.expander(f"Scan notes ({len(st.session_state['scan_log'])})"):
        for line in st.session_state["scan_log"]:
            st.write(line)

if summary.empty:
    st.warning("The scan returned no usable 10 Hz streams. See the scan notes above.")
    st.stop()

st.caption(
    f"Read `{st.session_state['velocity_col_used']}` as "
    f"**{st.session_state['units_used']}** "
    f"({'auto-detected' if units_mode == 'Auto-detect' else 'set manually'})."
)

st.subheader("3. Results")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Streams analysed", len(summary))
m2.metric(f"Over {threshold:g} km/h", int(summary["over_threshold"].sum()))
m3.metric("Threshold efforts", int(len(efforts)))
m4.metric("Suspect artifact samples", int(len(artifacts)))

fastest = summary.sort_values("peak_kmh", ascending=False).iloc[0]
st.success(
    f"Fastest sample: **{fastest['peak_kmh']:g} km/h** — {fastest['athlete']} "
    f"on device **{fastest['device_id']}** in *{fastest['activity_name']}* "
    f"({fastest['activity_start']}). "
    f"Artifact-screened peak for that stream: **{fastest['clean_peak_kmh']} km/h**."
)

(tab_flag, tab_board, tab_art, tab_out, tab_chart, tab_map,
 tab_replay) = st.tabs(
    [
        f"Over {threshold:g} km/h",
        "Athlete leaderboard",
        "Suspect artifacts",
        "Statistical outliers",
        "Velocity trace",
        "Session map",
        "Replay",
    ]
)

with tab_flag:
    st.markdown(
        f"Contiguous efforts above **{threshold:g} km/h**, one row per effort. "
        "`max_accel_ms2` is the steepest sample-to-sample acceleration inside "
        "the effort — a large value means the effort is worth eyeballing on the "
        "trace before it goes in a report."
    )
    if efforts.empty:
        st.info(f"Nothing exceeded {threshold:g} km/h in the scanned streams.")
    else:
        view = front_columns(efforts, ID_COLS).sort_values("peak_kmh", ascending=False)
        st.dataframe(view, width="stretch", hide_index=True)
        st.download_button(
            "Download efforts CSV",
            view.to_csv(index=False).encode(),
            file_name=f"velocity_efforts_over_{threshold:g}kmh_{start_date}_{end_date}.csv",
            mime="text/csv",
        )

with tab_board:
    board = summary.copy()
    board = front_columns(
        board,
        ["athlete", "device_id", "activity_name", "activity_start", "peak_kmh",
         "clean_peak_kmh"],
    ).sort_values("peak_kmh", ascending=False)
    st.dataframe(board, width="stretch", hide_index=True)

    per_athlete = (
        summary.groupby("athlete", as_index=False)
        .agg(
            peak_kmh=("peak_kmh", "max"),
            clean_peak_kmh=("clean_peak_kmh", "max"),
            streams=("samples", "count"),
            artifact_samples=("artifact_samples", "sum"),
        )
        .sort_values("peak_kmh", ascending=False)
    )
    st.markdown("**Best of each athlete across the range**")
    st.dataframe(per_athlete, width="stretch", hide_index=True)
    st.download_button(
        "Download leaderboard CSV",
        board.to_csv(index=False).encode(),
        file_name=f"velocity_leaderboard_{start_date}_{end_date}.csv",
        mime="text/csv",
    )

with tab_art:
    st.markdown(
        "Samples that are physically implausible — acceleration outside human "
        "limits between two 10 Hz samples, or a one-off jump the surrounding "
        "samples do not support. Treat these as **data quality**, not as efforts: "
        "a device throwing these repeatedly is worth pulling from the field."
    )
    if artifacts.empty:
        st.info("No implausible samples found at the current limits.")
    else:
        view = front_columns(artifacts, ID_COLS).sort_values("v_kmh", ascending=False)
        st.dataframe(view, width="stretch", hide_index=True)

        by_device = (
            artifacts.groupby(["device_id", "activity_name"], as_index=False)
            .agg(suspect_samples=("t", "count"), worst_kmh=("v_kmh", "max"))
            .sort_values("suspect_samples", ascending=False)
        )
        st.markdown("**Suspect samples by device**")
        st.dataframe(by_device, width="stretch", hide_index=True)
        st.download_button(
            "Download artifacts CSV",
            view.to_csv(index=False).encode(),
            file_name=f"velocity_artifacts_{start_date}_{end_date}.csv",
            mime="text/csv",
        )

with tab_out:
    st.markdown(
        f"Samples more than **{z_threshold:g}** robust z-scores above the "
        "athlete's own moving-sample median for that session. Median/MAD based, "
        "so a cluster of spikes cannot hide itself by inflating the spread."
    )
    if outliers.empty:
        st.info("No statistical outliers at the current z threshold.")
    else:
        view = front_columns(outliers, ID_COLS).sort_values("robust_z", ascending=False)
        st.dataframe(view, width="stretch", hide_index=True)
        st.download_button(
            "Download outliers CSV",
            view.to_csv(index=False).encode(),
            file_name=f"velocity_outliers_{start_date}_{end_date}.csv",
            mime="text/csv",
        )

with tab_chart:
    traces = st.session_state["traces"]
    if not traces:
        st.info("No traces retained from this scan.")
    else:
        options = {}
        for _, row in summary.iterrows():
            key = f"{row['activity_id']}|{row['athlete_id']}|{row['stream_type']}"
            if key in traces:
                options[
                    f"{row['athlete']} — dev {row['device_id']} — "
                    f"{row['activity_name']} ({row['peak_kmh']:g} km/h peak)"
                ] = key
        pick = st.selectbox("Stream", list(options.keys()))
        key = options[pick]
        trace = traces[key]

        act_id, ath_id, stream = key.split("|")
        eff = efforts[
            (efforts["activity_id"] == act_id) & (efforts["athlete_id"] == ath_id)
        ] if not efforts.empty else pd.DataFrame()
        art = artifacts[
            (artifacts["activity_id"] == act_id) & (artifacts["athlete_id"] == ath_id)
        ] if not artifacts.empty else pd.DataFrame()
        out = outliers[
            (outliers["activity_id"] == act_id) & (outliers["athlete_id"] == ath_id)
        ] if not outliers.empty else pd.DataFrame()

        t0 = float(trace["t"].iloc[0])
        elapsed = (trace["t"] - t0) / 60.0

        fig = go.Figure()
        for _, e in eff.iterrows():
            fig.add_vrect(
                x0=(e["start_t"] - t0) / 60.0,
                x1=(e["end_t"] - t0) / 60.0,
                fillcolor="rgba(56,142,60,0.18)",
                line_width=0,
                layer="below",
            )
        fig.add_trace(
            go.Scattergl(
                x=elapsed, y=trace["v_kmh"], mode="lines", name="velocity",
                line=dict(width=1, color="#2f6fdb"),
                hovertemplate="%{y:.1f} km/h at %{x:.2f} min<extra></extra>",
            )
        )
        fig.add_hline(
            y=threshold, line_dash="dash", line_color="#c62828",
            annotation_text=f"{threshold:g} km/h", annotation_position="top left",
        )
        if not art.empty:
            fig.add_trace(
                go.Scattergl(
                    x=(art["t"] - t0) / 60.0, y=art["v_kmh"], mode="markers",
                    name="suspect artifact",
                    marker=dict(symbol="x", size=9, color="#c62828"),
                    text=art["artifact_reason"],
                    hovertemplate="%{y:.1f} km/h — %{text}<extra></extra>",
                )
            )
        if not out.empty:
            fig.add_trace(
                go.Scattergl(
                    x=(out["t"] - t0) / 60.0, y=out["v_kmh"], mode="markers",
                    name="statistical outlier",
                    marker=dict(symbol="circle-open", size=11, color="#ef6c00"),
                    hovertemplate="%{y:.1f} km/h (z=%{text:.1f})<extra></extra>",
                    text=out["robust_z"],
                )
            )
        fig.update_layout(
            height=460,
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis_title="elapsed (min)",
            yaxis_title="velocity (km/h)",
            hovermode="x unified",
            legend=dict(orientation="h", y=1.12, x=0),
        )
        st.plotly_chart(fig, width="stretch")

        zoom = st.checkbox("Zoom to the fastest 20 seconds")
        if zoom:
            peak_i = int(np.argmax(trace["v_kmh"].values))
            centre = float(elapsed.iloc[peak_i])
            fig.update_xaxes(range=[centre - 10 / 60, centre + 10 / 60])
            st.plotly_chart(fig, width="stretch", key="zoomed")

with tab_map:
    traces = st.session_state["traces"]
    pal = VIZ[theme_mode()]
    MapTrace, map_key = map_trace_factory()

    act_names = activity_options(summary)
    map_act = st.selectbox("Activity", act_names, key="map_activity")
    act_rows = summary[summary["activity_name"] == map_act]

    # Split GPS streams (lat/long) from LPS streams (local x/y pitch coords).
    gps_rows, lps_rows = [], []
    for _, row in act_rows.iterrows():
        key = f"{row['activity_id']}|{row['athlete_id']}|{row['stream_type']}"
        trace = traces.get(key)
        if trace is None or trace.empty:
            continue
        if not gps_fixes(trace).empty:
            gps_rows.append((row, key, trace))
        elif {"x", "y"} <= set(trace.columns):
            lps_rows.append((row, key, trace))

    if not gps_rows and not lps_rows:
        st.info(
            "No position data in these streams. Catapult only returns `lat`/`long` "
            "when the tenant exposes them on the 10 Hz endpoint — indoor LPS "
            "sessions carry local `x`/`y` pitch coordinates instead."
        )
    elif not gps_rows:
        st.info(
            f"**{map_act}** has local pitch coordinates (`x`/`y`) but no GPS fix — "
            "that is an indoor LPS session, so there is no place on Earth to plot. "
            "The pitch-relative layout is drawn below."
        )
        row, key, trace = lps_rows[0]
        pitch = trace.dropna(subset=["x", "y"])
        step = stride_for(len(pitch))
        fig = go.Figure(
            go.Scattergl(
                x=pitch["x"][::step], y=pitch["y"][::step], mode="markers",
                marker=dict(size=4, color=pitch["v_kmh"][::step],
                            colorscale=pal["speed_scale"],
                            colorbar=dict(title="km/h")),
                name=str(row["athlete"]),
                hovertemplate="%{marker.color:.1f} km/h<extra></extra>",
            )
        )
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        fig.update_layout(height=520, xaxis_title="x (m)", yaxis_title="y (m)",
                          margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
    else:
        all_fixes = pd.concat([gps_fixes(t) for _, _, t in gps_rows])
        # One colour scale for the whole activity, so two athletes' maps mean
        # the same thing. Auto-ranging per athlete would make a slow session
        # look as fast as a quick one.
        speed_max = float(np.ceil(all_fixes["v_kmh"].max()))
        view = view_for_bounds(all_fixes["lat"], all_fixes["long"])
        width_m, height_m = span_metres(all_fixes["lat"], all_fixes["long"])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Streams with GPS", len(gps_rows))
        c2.metric("Position fixes", f"{len(all_fixes):,}")
        c3.metric("Area covered", f"{width_m} × {height_m} m")
        c4.metric("Centre", f"{view['lat']:.5f}, {view['lon']:.5f}")
        st.caption(
            f"[Open this location in Google Maps]"
            f"(https://www.google.com/maps/search/?api=1&query="
            f"{view['lat']:.6f},{view['lon']:.6f}) · "
            "the area figure is the bounding box of every fix, so a stray "
            "position error inflates it."
        )

        opt1, opt2, opt3 = st.columns([2, 2, 1])
        with opt1:
            mode = st.radio(
                "View", ["Whole session", "One athlete"],
                horizontal=True, key="map_mode",
            )
        with opt2:
            basemap_choice = st.radio(
                "Basemap", ["Map", "Satellite"],
                horizontal=True, key="map_basemap",
                help="Satellite is Esri World Imagery — no API key needed. Use it "
                     "to confirm which pitch a session was on. Imagery is native "
                     "to about zoom 19 and upscales past that, so it goes soft "
                     "rather than blank when you zoom right in.",
            )
        with opt3:
            show_flags = st.checkbox("Mark spikes", value=True, key="map_flags")

        # Satellite imagery is a dark, busy, mostly-green surface. Overlay
        # colours have to be chosen against it, not against a pale basemap:
        # the speed ramp flips so fast reads bright, the recessive path goes
        # light, and legend text needs a backdrop to stay readable.
        satellite = basemap_choice == "Satellite"
        basemap = SATELLITE_STYLE if satellite else pal["basemap"]
        overlay = dict(pal)
        if satellite:
            overlay["speed_scale"] = SEQ_BLUE_ON_IMAGERY
            overlay["path"] = "#dcdcd6"
            overlay["ink"] = "#ffffff"
        legend_bg = "rgba(20,20,18,0.65)" if satellite else "rgba(0,0,0,0)"
        # Plotly's map traces have no marker outline, so a halo is drawn as a
        # larger marker underneath - the "surface ring on overlapping marks".
        halo = "#ffffff" if satellite else "#fcfcfb"

        labels = {
            f"{r['athlete']} — dev {r['device_id']}": (r, k, t)
            for r, k, t in gps_rows
        }
        fig = go.Figure()

        if mode == "One athlete":
            pick_map = st.selectbox("Athlete", list(labels.keys()), key="map_athlete")
            row, key, trace = labels[pick_map]
            fixes = gps_fixes(trace)
            step = stride_for(len(fixes))
            thinned = fixes.iloc[::step]

            fig.add_trace(
                MapTrace(
                    lat=thinned["lat"], lon=thinned["long"], mode="lines",
                    line=dict(width=1.5, color=overlay["path"]),
                    name="path", hoverinfo="skip", showlegend=False,
                )
            )
            fig.add_trace(
                MapTrace(
                    lat=thinned["lat"], lon=thinned["long"], mode="markers",
                    marker=dict(
                        size=5, color=thinned["v_kmh"],
                        colorscale=overlay["speed_scale"],
                        cmin=0, cmax=speed_max,
                        colorbar=dict(title="km/h", thickness=12, len=0.7,
                                      tickfont=dict(color=overlay["ink"]),
                                      title_font=dict(color=overlay["ink"]),
                                      bgcolor=legend_bg),
                    ),
                    name=str(row["athlete"]),
                    customdata=np.stack([(thinned["t"] - fixes["t"].iloc[0]) / 60.0], -1),
                    hovertemplate="%{marker.color:.1f} km/h at %{customdata[0]:.2f} min"
                                  "<extra></extra>",
                )
            )
            view = view_for_bounds(fixes["lat"], fixes["long"])
            focus = [(row, key, trace)]
        else:
            highlight = st.multiselect(
                "Highlight up to three athletes",
                list(labels.keys()), default=[], key="map_highlight",
                max_selections=MAX_HIGHLIGHT,
                help="Everyone else stays grey. Three is the limit at which "
                     "colours remain distinguishable to colourblind readers on "
                     "an overlapping plot.",
            )
            first_grey = True
            for label, (row, key, trace) in labels.items():
                if label in highlight:
                    continue
                fixes = gps_fixes(trace)
                step = stride_for(len(fixes), budget=4000)
                fig.add_trace(
                    MapTrace(
                        lat=fixes["lat"][::step], lon=fixes["long"][::step],
                        mode="lines", line=dict(width=1, color=overlay["path"]),
                        name="other athletes", legendgroup="other",
                        showlegend=first_grey, hoverinfo="skip",
                    )
                )
                first_grey = False
            for i, label in enumerate(highlight):
                row, key, trace = labels[label]
                fixes = gps_fixes(trace)
                step = stride_for(len(fixes), budget=8000)
                fig.add_trace(
                    MapTrace(
                        lat=fixes["lat"][::step], lon=fixes["long"][::step],
                        mode="lines",
                        line=dict(width=2, color=overlay["series"][i]),
                        name=str(row["athlete"]),
                        hovertemplate=f"{row['athlete']} — dev {row['device_id']}"
                                      "<extra></extra>",
                    )
                )
            focus = [labels[label] for label in highlight] or gps_rows

        # Spike overlays, drawn last so they sit on top.
        flag_rows = []
        if show_flags:
            eff_pts, art_pts = [], []
            for row, key, trace in focus:
                fixes = gps_fixes(trace)
                mine = lambda frame: frame[
                    (frame["activity_id"] == row["activity_id"])
                    & (frame["athlete_id"] == row["athlete_id"])
                ] if not frame.empty else pd.DataFrame()

                e = mine(efforts)
                if not e.empty and "peak_sample_index" in e.columns:
                    located = locate_flags(e, fixes, "peak_sample_index")
                    if not located.empty:
                        located["athlete"] = row["athlete"]
                        located["device_id"] = row["device_id"]
                        eff_pts.append(located)
                a = mine(artifacts)
                if not a.empty:
                    located = locate_flags(a, fixes, "sample_index")
                    if not located.empty:
                        located["athlete"] = row["athlete"]
                        located["device_id"] = row["device_id"]
                        art_pts.append(located)

            if eff_pts:
                pts = pd.concat(eff_pts, ignore_index=True)
                flag_rows.append(pts.assign(kind=f"over {threshold:g} km/h"))
                fig.add_trace(
                    MapTrace(
                        lat=pts["lat"], lon=pts["long"], mode="markers",
                        marker=dict(size=15, color=halo), hoverinfo="skip",
                        showlegend=False,
                    )
                )
                fig.add_trace(
                    MapTrace(
                        lat=pts["lat"], lon=pts["long"], mode="markers",
                        marker=dict(size=11, color=overlay["effort"]),
                        name=f"peak of an effort over {threshold:g} km/h",
                        customdata=np.stack(
                            [pts["athlete"].astype(str),
                             pts["device_id"].astype(str)], -1
                        ),
                        hovertemplate="%{customdata[0]} — dev %{customdata[1]}<br>"
                                      "peak %{text:.1f} km/h<extra></extra>",
                        text=pts["v_kmh"],
                    )
                )
            if art_pts:
                pts = pd.concat(art_pts, ignore_index=True)
                flag_rows.append(pts.assign(kind="suspect artifact"))
                fig.add_trace(
                    MapTrace(
                        lat=pts["lat"], lon=pts["long"], mode="markers",
                        marker=dict(size=17, color=halo), hoverinfo="skip",
                        showlegend=False,
                    )
                )
                fig.add_trace(
                    MapTrace(
                        lat=pts["lat"], lon=pts["long"], mode="markers",
                        marker=dict(size=13, color=overlay["artifact"]),
                        name="suspect artifact",
                        customdata=np.stack(
                            [pts["athlete"].astype(str),
                             pts["device_id"].astype(str),
                             pts["label"].astype(str)], -1
                        ),
                        hovertemplate="%{customdata[0]} — dev %{customdata[1]}<br>"
                                      "%{text:.1f} km/h — %{customdata[2]}<extra></extra>",
                        text=pts["v_kmh"],
                    )
                )

        fig.update_layout(
            **{map_key: dict(style=basemap, center=dict(lat=view["lat"],
                                                        lon=view["lon"]),
                             zoom=view["zoom"])},
            height=560,
            margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(orientation="h", y=1.06, x=0,
                        font=dict(color=overlay["ink"]),
                        bgcolor=legend_bg),
            showlegend=True,
        )
        st.plotly_chart(fig, width="stretch")
        if satellite:
            st.caption("Imagery © Esri, Maxar, Earthstar Geographics.")

        if flag_rows:  # noqa: SIM102 - table follows the figure
            table = pd.concat(flag_rows, ignore_index=True)[
                ["kind", "athlete", "device_id", "v_kmh", "lat", "long", "label"]
            ].sort_values("v_kmh", ascending=False)
            with st.expander(f"Mapped spikes ({len(table)}) as a table"):
                st.dataframe(table, width="stretch", hide_index=True)
            st.download_button(
                "Download mapped spikes CSV",
                table.to_csv(index=False).encode(),
                file_name=f"mapped_spikes_{map_act}_{start_date}_{end_date}.csv"
                          .replace(" ", "_"),
                mime="text/csv",
            )

with tab_replay:
    traces = st.session_state["traces"]
    pal = VIZ[theme_mode()]
    dark = theme_mode() == "dark"

    st.markdown(
        "Play the session back on the map. Scrub the timeline, jump between "
        "flagged spikes, and watch a dot flare red the moment it crosses "
        f"**{threshold:g} km/h** — the quickest way to tell a real sprint from "
        "a positioning error is to watch what the athlete does either side of it."
    )

    rep_act = st.selectbox(
        "Activity", activity_options(summary), key="rep_activity"
    )
    rep_rows = summary[summary["activity_name"] == rep_act]

    candidates = {}
    for _, row in rep_rows.iterrows():
        key = f"{row['activity_id']}|{row['athlete_id']}|{row['stream_type']}"
        trace = traces.get(key)
        if trace is None:
            continue
        fixes = gps_fixes(trace)
        if fixes.empty:
            continue
        candidates[f"{row['athlete']} — dev {row['device_id']}"] = (row, key, fixes)

    if not candidates:
        st.info(
            "No GPS positions in this activity, so there is nothing to replay. "
            "Indoor LPS sessions carry local x/y coordinates only — the Session "
            "map tab draws those as a pitch layout."
        )
    else:
        picked = st.multiselect(
            "Athletes", list(candidates.keys()),
            default=list(candidates.keys())[:1],
            max_selections=MAX_REPLAY_ATHLETES,
            key="rep_athletes",
            help=f"Up to {MAX_REPLAY_ATHLETES} at once. Each dot carries a name "
                 "chip, so you can still tell them apart where paths cross.",
        )
        c1, c2 = st.columns([1, 3])
        with c1:
            rep_sat = st.radio("Basemap", ["Satellite", "Map"], horizontal=True,
                               key="rep_basemap")
        with c2:
            st.caption(
                "Satellite is usually the right call here — seeing the athlete "
                "move against the actual pitch markings is what makes a bad fix "
                "obvious."
            )

        if not picked:
            st.info("Pick at least one athlete.")
        else:
            chosen = [candidates[label] for label in picked]
            all_fix = pd.concat([f for _, _, f in chosen])
            origin_t = float(min(f["t"].iloc[0] for _, _, f in chosen))
            end_t = float(max(f["t"].iloc[-1] for _, _, f in chosen))
            duration = max(1.0, end_t - origin_t)
            base_lat = float(all_fix["lat"].mean())
            base_lon = float(all_fix["long"].mean())
            hz = replay_stride_hz(len(chosen), duration)

            athletes, spikes, spike_feats = [], [], []
            for i, (row, key, fixes) in enumerate(chosen):
                track = resample_track(fixes, hz=hz, t_start=origin_t, t_end=end_t)
                enc = encode_track(track, base_lat, base_lon)
                name = str(row["athlete"])
                short = (str(int(row["jersey"])) if pd.notna(row.get("jersey"))
                         else name.split()[-1][:6])
                athletes.append({
                    **enc,
                    "name": name,
                    "short": short,
                    "colour": REPLAY_COLOURS[i % len(REPLAY_COLOURS)],
                    "baseLat": base_lat,
                    "baseLon": base_lon,
                })

                def collect(frame, index_col, time_col, kind, colour,
                            _row=row, _fixes=fixes, _name=name):
                    if frame.empty or index_col not in frame.columns:
                        return
                    mine = frame[
                        (frame["activity_id"] == _row["activity_id"])
                        & (frame["athlete_id"] == _row["athlete_id"])
                    ]
                    located = locate_flags(mine, _fixes, index_col, time_col)
                    if located.empty or "flag_t" not in located.columns:
                        return
                    for _, hit in located.iterrows():
                        spikes.append({
                            "t": round(float(hit["flag_t"]) - origin_t, 2),
                            "kind": kind,
                            "name": _name,
                            "v": round(float(hit["v_kmh"]), 1),
                        })
                        spike_feats.append({
                            "type": "Feature",
                            "properties": {"colour": colour},
                            "geometry": {
                                "type": "Point",
                                "coordinates": [float(hit["long"]), float(hit["lat"])],
                            },
                        })

                collect(efforts, "peak_sample_index", "peak_t",
                        "effort", pal["effort"])
                collect(artifacts, "sample_index", "t",
                        "artifact", pal["artifact"])

            spikes.sort(key=lambda s: s["t"])
            payload = {
                "athletes": athletes,
                "spikes": spikes,
                "spikeGeo": {"type": "FeatureCollection", "features": spike_feats},
                "duration": round(duration, 2),
                "originT": round(origin_t, 2),
                "threshold": float(threshold),
                # Robust ceiling: scaling the timeline to a 58 km/h artifact
                # would squash every real stride onto the floor of the chart.
                "vmax": float(np.ceil(max(
                    threshold * 1.15,
                    float(all_fix["v_kmh"].quantile(0.999)),
                ))),
                "centre": view_for_bounds(all_fix["lat"], all_fix["long"],
                                          quantile=0.995),
                "style": (SATELLITE_STYLE if rep_sat == "Satellite"
                          else CARTO_STYLE_URLS[pal["basemap"]]),
            }
            comp_theme = {
                "dark": dark,
                "ink": pal["ink"],
                "surface2": "#262624" if dark else "#f1f1ee",
                "border": "#3a3a37" if dark else "#d8d8d2",
                "accent": pal["series"][0],
                "threshold": pal["artifact"],
                "effort": pal["effort"],
                "artifact": pal["artifact"],
                "playhead": pal["ink"],
            }
            components.html(
                build_replay_html(payload, comp_theme, map_height=460),
                height=640, scrolling=False,
            )
            st.caption(
                f"Playing {len(athletes)} athlete(s) at {hz:g} Hz over "
                f"{duration / 60:.1f} min, {len(spikes)} flagged spike(s) on the "
                "timeline. "
                + ("Imagery © Esri, Maxar, Earthstar Geographics."
                   if rep_sat == "Satellite" else "")
            )

st.divider()
st.caption(
    "Notes — Catapult reports 10 Hz velocity as `v` (smoothed) in m/s and `rv` "
    "(raw) in m/s; the raw channel is where positioning artifacts show up most "
    "clearly. Device numbers come from the sensor payload's `device_id`, falling "
    "back to the activity's athlete list. Times are shown as elapsed minutes "
    f"from the first sample; activity stamps are {TZ}."
)
