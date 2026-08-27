"""
Verification against synthetic 10 Hz traces with known, planted spikes.

Run:  python test_spike_detect.py
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd

from catapult_api import CatapultClient, detect_velocity_units, pick_velocity_column
from spike_detect import (
    SpikeSettings,
    analyse_stream,
    artifact_flags,
    prepare,
    statistical_outliers,
    threshold_efforts,
)

KMH = 1 / 3.6
FAILURES: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        FAILURES.append(label)


# ---------------------------------------------------------------------------
# Synthetic trace builder
# ---------------------------------------------------------------------------


def synth_trace(seed: int = 7) -> pd.DataFrame:
    """
    30 minutes at 10 Hz: jogging baseline, two genuine sprints, one planted
    single-sample GPS glitch, and one planted teleport pair.

    Planted ground truth
    --------------------
    sprint A : t = 300.0 s, peak 36.5 km/h, ~2.5 s above 35
    sprint B : t = 900.0 s, peak 38.2 km/h, ~2.0 s above 35
    glitch   : t = 600.0 s, single sample at 61 km/h (isolated, huge accel)
    teleport : t = 1200.0 s, two samples at 48 km/h from a 12 km/h baseline
    """
    rng = np.random.default_rng(seed)
    n = 30 * 60 * 10
    t = np.arange(n) / 10.0

    # Jogging baseline with slow undulation, 6-14 km/h, plus walking blocks.
    base_kmh = 10 + 3 * np.sin(t / 40.0) + rng.normal(0, 0.35, n)
    base_kmh[(t > 100) & (t < 160)] = rng.normal(1.2, 0.3, ((t > 100) & (t < 160)).sum())
    base_kmh = np.clip(base_kmh, 0, None)

    def plant_sprint(centre: float, peak_kmh: float, rise: float = 2.2) -> None:
        window = (t > centre - rise * 2) & (t < centre + rise * 2)
        local = t[window] - centre
        shape = np.exp(-(local**2) / (2 * (rise / 2.0) ** 2))
        base_kmh[window] = np.maximum(base_kmh[window], peak_kmh * shape)

    plant_sprint(300.0, 36.5)
    plant_sprint(900.0, 38.2)

    v_kmh = base_kmh.copy()

    glitch_i = int(600.0 * 10)
    v_kmh[glitch_i] = 61.0

    tele_i = int(1200.0 * 10)
    v_kmh[tele_i] = 48.0
    v_kmh[tele_i + 1] = 48.5

    frame = pd.DataFrame(
        {
            "ts": np.floor(t).astype(int) + 1_700_000_000,
            "cs": ((t % 1) * 100).round().astype(int),
            "v": v_kmh * KMH,          # payload is m/s, as the API returns
            "rv": v_kmh * KMH,
            "o": np.cumsum(v_kmh * KMH * 0.1),
            "pq": 95.0,
            "hdop": 0.9,
        }
    )
    frame.loc[glitch_i, ["pq", "hdop"]] = [42.0, 3.4]
    return frame


# ---------------------------------------------------------------------------
# Tests - detectors
# ---------------------------------------------------------------------------

print("\n[1] Preparation and unit handling")
raw = synth_trace()
check("velocity column resolves to 'v'", pick_velocity_column(raw) == "v")
check("velocity column resolves to 'rv' when raw preferred",
      pick_velocity_column(raw, prefer_raw=True) == "rv")
check("m/s payload detected as m/s", detect_velocity_units(raw["v"]) == "m/s")
check("km/h payload detected as km/h",
      detect_velocity_units(raw["v"] * 3.6) == "km/h")

prepared = prepare(raw, "v", "m/s")
check("time axis reconstructed at 10 Hz",
      abs(float(prepared["dt"].median()) - 0.1) < 1e-6,
      f"median dt = {prepared['dt'].median()}")
check("sample count preserved", len(prepared) == len(raw))
check("km/h conversion correct",
      abs(float(prepared["v_kmh"].max()) - 61.0) < 0.01,
      f"max = {prepared['v_kmh'].max()}")

# Same trace expressed in km/h must give identical results.
raw_kmh = raw.copy()
raw_kmh["v"] = raw["v"] * 3.6
prepared_kmh = prepare(raw_kmh, "v", "km/h")
check("km/h payload yields the same m/s series",
      np.allclose(prepared["v_ms"], prepared_kmh["v_ms"], atol=1e-9))

print("\n[2] Threshold efforts (> 35 km/h)")
settings = SpikeSettings()
efforts = threshold_efforts(prepared, settings)
peaks = sorted(efforts["peak_kmh"].tolist(), reverse=True)
check("finds the planted spikes and sprints", len(efforts) >= 3, f"got {len(efforts)}")
check("glitch peak reported at 61 km/h", any(abs(p - 61.0) < 0.05 for p in peaks), str(peaks))
check("sprint A peak near 36.5 km/h", any(abs(p - 36.5) < 0.3 for p in peaks), str(peaks))
check("sprint B peak near 38.2 km/h", any(abs(p - 38.2) < 0.3 for p in peaks), str(peaks))
check("efforts carry duration and sample count",
      {"duration_s", "samples", "distance_m"} <= set(efforts.columns))
sprint_a = efforts.loc[(efforts["peak_kmh"] - 36.5).abs() < 0.3].iloc[0]
check("sprint A duration above the line is plausible",
      0.5 <= sprint_a["duration_s"] <= 6.0, f"{sprint_a['duration_s']} s")

# min_effort_samples must be able to exclude the single-sample glitch.
strict = threshold_efforts(prepared, SpikeSettings(min_effort_samples=5))
check("raising min samples drops the 1-sample glitch",
      not any(abs(p - 61.0) < 0.05 for p in strict["peak_kmh"].tolist()),
      str(strict["peak_kmh"].tolist()))

print("\n[3] Artifact detection")
arts = artifact_flags(prepared, settings)
art_times = arts["t"].values - prepared["t"].iloc[0]
check("flags the single-sample glitch",
      any(abs(x - 600.0) < 0.15 for x in art_times), str(art_times[:8]))
check("flags the teleport pair",
      any(abs(x - 1200.0) < 0.25 for x in art_times), str(art_times[:8]))
check("does NOT flag the genuine sprints",
      not any(abs(x - 300.0) < 1.5 for x in art_times)
      and not any(abs(x - 900.0) < 1.5 for x in art_times),
      f"flagged times near sprints: {[round(x,1) for x in art_times if abs(x-300)<3 or abs(x-900)<3]}")
check("reasons are populated", arts["artifact_reason"].str.len().gt(0).all())
check("low positional quality corroborated when asked",
      artifact_flags(prepared, SpikeSettings(pq_floor=80.0))["artifact_reason"]
      .str.contains("positional quality").any())

print("\n[4] Statistical outliers")
outs = statistical_outliers(prepared, settings)
check("returns outliers", not outs.empty, f"{len(outs)} rows")
check("the glitch is the most extreme z",
      abs(float(outs.sort_values('robust_z', ascending=False).iloc[0]["v_kmh"]) - 61.0) < 0.05,
      str(outs.sort_values('robust_z', ascending=False).head(2)["v_kmh"].tolist()))
check("standing samples excluded from the distribution",
      float(outs["v_kmh"].min()) > 20.0, f"min flagged = {outs['v_kmh'].min()}")
flat = pd.DataFrame({"ts": np.arange(1000), "cs": 0, "v": np.full(1000, 3.0)})
check("a flat trace produces no outliers (MAD = 0 guarded)",
      statistical_outliers(prepare(flat, "v", "m/s"), settings).empty)

print("\n[5] End-to-end analyse_stream")
meta = {"activity_name": "Wed Main Session", "device_id": 14231, "athlete": "Test Athlete"}
result = analyse_stream(raw, "v", "m/s", settings, meta)
s = result.summary
check("summary carries activity and device", s["activity_name"] == "Wed Main Session"
      and s["device_id"] == 14231)
check("peak_kmh is the glitch", abs(s["peak_kmh"] - 61.0) < 0.05, str(s["peak_kmh"]))
check("clean_peak_kmh excludes the glitch", s["clean_peak_kmh"] < 40.0,
      f"clean peak = {s['clean_peak_kmh']}")
check("clean_peak_kmh keeps the real sprint",
      abs(s["clean_peak_kmh"] - 38.2) < 0.5, f"clean peak = {s['clean_peak_kmh']}")
check("over_threshold true", s["over_threshold"] is True)
check("credible efforts counted", s["credible_efforts"] >= 2, str(s["credible_efforts"]))
check("duration reported ~30 min", abs(s["duration_min"] - 30.0) < 0.2,
      str(s["duration_min"]))
check("id columns copied onto detail frames",
      "device_id" in result.efforts.columns and "device_id" in result.artifacts.columns)

print("\n[6] Empty and malformed input")
check("empty frame handled", analyse_stream(pd.DataFrame(), "v", "m/s", settings).summary["samples"] == 0)
check("missing velocity column handled", prepare(raw.drop(columns=["v", "rv"]), "v", "m/s").empty)
nan_frame = pd.DataFrame({"ts": np.arange(500) + 1e9, "cs": 0, "v": [np.nan] * 500})
check("all-NaN velocity does not raise",
      threshold_efforts(prepare(nan_frame, "v", "m/s"), settings).empty)
dupe = raw.copy()
dupe.loc[:, "cs"] = 0  # every sample stamped on the same second
check("duplicate timestamps do not divide by zero",
      np.isfinite(prepare(dupe, "v", "m/s")["accel_implied"]).all())


# ---------------------------------------------------------------------------
# Tests - API client against a stub server
# ---------------------------------------------------------------------------

print("\n[7] API client against a stub OpenField server")

SENSOR_PAYLOAD = [
    {
        "athlete_id": "ath-1",
        "device_id": 14231,
        "activity_id": "act-1",
        "athlete_first_name": "Sam",
        "athlete_last_name": "Kerr",
        "jersey": 20,
        "team_name": "First XI",
        "stream_type": "gps",
        "data": [
            {"ts": 1700000000, "cs": 0, "v": 9.9, "rv": 10.1, "o": 1.0},
            {"ts": 1700000000, "cs": 10, "v": 10.4, "rv": 10.6, "o": 2.0},
            {"ts": 1700000000, "cs": 20, "v": 16.8, "rv": 17.2, "o": 3.7},
        ],
    }
]
ACTIVITIES_PAYLOAD = [
    {"id": "act-1", "name": "Wed Main Session",
     "start_time": 1700000000, "end_time": 1700005400, "athlete_count": 24},
    {"id": "act-2", "name": "Sat Match",
     "start_time": 1700400000, "end_time": 1700406000, "athlete_count": 20},
]
ATHLETES_PAYLOAD = [
    {"id": "ath-1", "first_name": "Sam", "last_name": "Kerr",
     "jersey": 20, "device_id": 14231},
]

seen_auth: list[str] = []


class Stub(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        seen_auth.append(self.headers.get("Authorization", ""))
        if self.path.endswith("/sensor"):
            body = SENSOR_PAYLOAD
        elif self.path.endswith("/athletes"):
            body = ATHLETES_PAYLOAD
        elif self.path.endswith("/activities"):
            body = ACTIVITIES_PAYLOAD
        elif "/unauthorised" in self.path:
            self.send_response(401)
            self.end_headers()
            return
        else:
            self.send_response(404)
            self.end_headers()
            return
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # silence
        pass


server = HTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_port}/api/v6"

client = CatapultClient(token="test-token", base_url=base, timeout=10)
acts = client.activities()
check("activities parsed", len(acts) == 2)
check("start_time converted to datetime", "start_time_dt" in acts.columns
      and pd.notna(acts["start_time_dt"]).all())
check("activities sorted newest first", acts.iloc[0]["id"] == "act-2")
check("bearer token sent", any(a == "Bearer test-token" for a in seen_auth), str(seen_auth[:2]))

ath = client.athletes_in_activity("act-1")
check("athletes parsed with device_id", int(ath.iloc[0]["device_id"]) == 14231)

sensor = client.sensor("act-1", "ath-1")
check("sensor flattened to one row per sample", len(sensor) == 3)
check("device_id carried onto every sample",
      (sensor["device_id"] == 14231).all())
check("athlete metadata carried", sensor["athlete_last_name"].iloc[0] == "Kerr")
check("stream_type carried", sensor["stream_type"].iloc[0] == "gps")

try:
    client._get("unauthorised")
    check("401 raises CatapultError", False, "no exception")
except Exception as exc:  # noqa: BLE001
    check("401 raises a readable error", "401" in str(exc), str(exc))

server.shutdown()

print("\n[8] The scan releases each fetched frame")
# Regression: the obvious `futures = {pool.submit(...)}; as_completed(futures)`
# pattern keeps every Future - and therefore every fetched DataFrame - alive
# for the whole scan. At ~20 MB per athlete-activity that is gigabytes across a
# squad-wide week, and the process is OOM-killed partway through with no
# traceback. weakref proves the frames are actually collectable as we go.
import gc  # noqa: E402
import weakref  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

from catapult_api import (  # noqa: E402
    CatapultError,
    peak_memory_mb,
    stream_completed,
)


class Payload:
    """Stands in for a fetched 10 Hz frame."""
    def __init__(self, n):
        self.n = n
        self.blob = bytearray(64 * 1024)


refs = {}
seen = []
jobs_list = [{"i": i} for i in range(12)]


def make(job):
    obj = Payload(job["i"])
    refs[job["i"]] = weakref.ref(obj)
    return job, obj


# The property that matters is per-item: once the loop has moved past a job,
# that job's frame must be collectable. Counting total live objects instead
# would conflate a leak with results that are simply computed-but-not-yet-
# consumed, which are legitimately still held.
released = []
previous = None
with ThreadPoolExecutor(max_workers=3) as pool:
    for job, result, err in stream_completed(pool, jobs_list, make):
        seen.append(job["i"])
        del result, err
        if previous is not None:
            gc.collect()
            released.append((previous, refs[previous]() is None))
        previous = job["i"]

gc.collect()
still_live = [i for i, r in refs.items() if r() is not None]

check("every job is yielded once", sorted(seen) == list(range(12)), str(sorted(seen)))
check("all payloads are collected by the end", not still_live, str(still_live))
check("each frame is released once the loop moves past it",
      all(dead for _, dead in released),
      str([i for i, dead in released if not dead]))

errors_seen = []


def boom(job):
    if job["i"] % 3 == 0:
        raise CatapultError(f"job {job['i']} failed")
    return job, Payload(job["i"])


with ThreadPoolExecutor(max_workers=3) as pool:
    for job, result, err in stream_completed(pool, jobs_list, boom):
        if err is not None:
            errors_seen.append(job["i"])
check("failures surface per job without killing the run",
      sorted(errors_seen) == [0, 3, 6, 9], str(sorted(errors_seen)))

mem = peak_memory_mb()
check("peak memory is reported as a sane number",
      mem is None or 10 < mem < 100_000, str(mem))

print("\n" + "=" * 62)
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S): " + "; ".join(FAILURES))
    raise SystemExit(1)
print("All checks passed.")
