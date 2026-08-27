"""
Checks for the replay: resampling, gap handling, payload encoding, and the
generated component document (including a real JS parse).

Run:  python test_replay.py
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

from replay import build_replay_html
from viz import (
    CARTO_STYLE_URLS,
    MAX_REPLAY_ATHLETES,
    REPLAY_COLOURS,
    SATELLITE_STYLE,
    encode_track,
    gps_fixes,
    locate_flags,
    replay_stride_hz,
    resample_track,
)

FAILURES: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        FAILURES.append(label)


BASE_LAT, BASE_LON = -37.825, 144.9835


def track(n=1000, hz=10.0, start=0.0):
    t = start + np.arange(n) / hz
    return pd.DataFrame({
        "t": t,
        "lat": BASE_LAT + np.sin(t / 20) * 4e-4,
        "long": BASE_LON + np.cos(t / 25) * 3e-4,
        "v_kmh": np.abs(np.sin(t / 7)) * 32,
        "sample_index": np.arange(n),
    })


print("\n[1] Resampling onto a uniform grid")
src = track(1000)                      # 100 s at 10 Hz
res = resample_track(src, hz=5.0)
check("grid spacing is exactly 1/hz", abs(res["dt"] - 0.2) < 1e-12, str(res["dt"]))
check("grid covers the session", abs(len(res["lat"]) - 500) <= 1, str(len(res["lat"])))
check("no NaNs in a clean track", not np.isnan(res["lat"]).any())
check("interpolated positions track the source",
      abs(float(res["lat"][100]) - float(src["lat"].iloc[200])) < 1e-9,
      f"{res['lat'][100]} vs {src['lat'].iloc[200]}")
check("speeds land in range",
      0 <= np.nanmin(res["v"]) and np.nanmax(res["v"]) <= 32.1)

print("\n[2] GPS dropouts are blanked, not interpolated across")
# Cut 20 s out of the middle. Interpolating would draw a straight line across
# the pitch and read as real movement.
gapped = pd.concat([track(300), track(300, start=50.0)], ignore_index=True)
res_gap = resample_track(gapped, hz=5.0)
nan_count = int(np.isnan(res_gap["lat"]).sum())
check("the dropout is blanked", nan_count > 50, f"{nan_count} blank grid points")
check("data either side survives",
      not np.isnan(res_gap["lat"][0]) and not np.isnan(res_gap["lat"][-1]))
# The gap runs 30 s -> 50 s, so index by time rather than by a fraction of
# the array - 35% of the grid is still inside real data.
mid = int(40.0 / res_gap["dt"])
check("the middle of the gap is blank", np.isnan(res_gap["lat"][mid]),
      f"index {mid} (t=40s) = {res_gap['lat'][mid]}")
edge = int(29.0 / res_gap["dt"])
check("data just before the gap survives", not np.isnan(res_gap["lat"][edge]),
      f"index {edge} (t=29s)")
res_tol = resample_track(gapped, hz=5.0, gap_s=60.0)
check("a generous gap tolerance interpolates instead",
      int(np.isnan(res_tol["lat"]).sum()) == 0)

print("\n[3] Shared time window across athletes")
a = track(600)                          # 0-60 s
b = track(600, start=30.0)              # 30-90 s
ra = resample_track(a, hz=5.0, t_start=0.0, t_end=90.0)
rb = resample_track(b, hz=5.0, t_start=0.0, t_end=90.0)
check("both athletes share one grid length", len(ra["lat"]) == len(rb["lat"]),
      f"{len(ra['lat'])} vs {len(rb['lat'])}")
check("late starter is blank before they began", np.isnan(rb["lat"][10]))
check("late starter has data once recording starts",
      not np.isnan(rb["lat"][300]), str(rb["lat"][300]))
check("early finisher is blank after they stopped", np.isnan(ra["lat"][-10]))

print("\n[4] Payload encoding")
enc = encode_track(res, BASE_LAT, BASE_LON)
check("encodes to plain ints and Nones",
      all(v is None or isinstance(v, int) for v in enc["lat"]))
check("round-trips within ~0.2 m",
      abs((BASE_LAT + enc["lat"][7] / 1e6) - float(res["lat"][7])) < 2e-6,
      str(BASE_LAT + enc["lat"][7] / 1e6))
check("speed round-trips within 0.05 km/h",
      abs(enc["v"][7] / 10 - float(res["v"][7])) < 0.05)
enc_gap = encode_track(res_gap, BASE_LAT, BASE_LON)
check("dropouts encode as null", any(v is None for v in enc_gap["lat"]))
check("payload is JSON-serialisable", isinstance(json.dumps(enc_gap), str))

raw_bytes = len(json.dumps([float(x) for x in res["lat"]]))
enc_bytes = len(json.dumps(enc["lat"]))
check("integer encoding is smaller than raw floats",
      enc_bytes < raw_bytes * 0.6, f"{enc_bytes} vs {raw_bytes} bytes")

print("\n[5] Rate selection")
check("a short single-athlete session gets full rate",
      replay_stride_hz(1, 600) == 10.0, str(replay_stride_hz(1, 600)))
check("a crowded 90-minute session drops rate",
      replay_stride_hz(6, 5400) < 10.0, str(replay_stride_hz(6, 5400)))
check("rate never falls below 2 Hz",
      replay_stride_hz(6, 100000) >= 2.0, str(replay_stride_hz(6, 100000)))
check("rate never exceeds 10 Hz",
      replay_stride_hz(1, 5) <= 10.0, str(replay_stride_hz(1, 5)))
check("degenerate input does not divide by zero",
      replay_stride_hz(0, 0) > 0)

print("\n[6] locate_flags keeps its own alignment")
# A flagged sample with no fix must not shift every later row by one.
trace = track(500)
trace.loc[100, ["lat", "long"]] = [np.nan, np.nan]
fixes = gps_fixes(trace)
points = pd.DataFrame({
    "sample_index": [50, 100, 300],
    "t": [5.0, 10.0, 30.0],
    "artifact_reason": ["a", "b", "c"],
})
located = locate_flags(points, fixes, "sample_index", "t")
check("the unfixed flag is dropped", len(located) == 2, str(len(located)))
check("times stay attached to the right rows",
      sorted(located["flag_t"].tolist()) == [5.0, 30.0],
      str(located["flag_t"].tolist()))
check("labels stay attached to the right rows",
      sorted(located["label"].tolist()) == ["a", "c"],
      str(located["label"].tolist()))
check("time column is optional",
      "flag_t" not in locate_flags(points, fixes, "sample_index").columns)

print("\n[7] Component document")
payload = {
    "athletes": [{
        **enc, "name": "Sam Kerr", "short": "20", "colour": REPLAY_COLOURS[0],
        "baseLat": BASE_LAT, "baseLon": BASE_LON,
    }],
    "spikes": [{"t": 12.0, "kind": "effort", "name": "Sam Kerr", "v": 36.8},
               {"t": 40.0, "kind": "artifact", "name": "Sam Kerr", "v": 58.0}],
    "spikeGeo": {"type": "FeatureCollection", "features": []},
    "duration": 100.0, "originT": 0.0, "threshold": 35.0, "vmax": 40.0,
    "centre": {"lat": BASE_LAT, "lon": BASE_LON, "zoom": 17.0},
    "style": SATELLITE_STYLE,
}
theme = {"dark": False, "ink": "#0b0b0b", "surface2": "#f1f1ee",
         "border": "#d8d8d2", "accent": "#2a78d6", "threshold": "#d03b3b",
         "effort": "#1baf7a", "artifact": "#d03b3b", "playhead": "#0b0b0b"}
html = build_replay_html(payload, theme)

check("no placeholder survived substitution",
      not re.search(r"__[A-Z_]+__", html),
      str(re.findall(r"__[A-Z_]+__", html)[:5]))
check("payload is embedded", '"Sam Kerr"' in html)
check("satellite style travels with it", "World_Imagery" in html)
check("carto style URL is a real style.json",
      CARTO_STYLE_URLS["carto-positron"].endswith("style.json"))
check("timeline, scrubber and transport are present",
      all(s in html for s in ['id="timeline"', 'id="scrub"', 'id="play"',
                              'id="next"', 'id="rate"']))
check("there is a fallback when the map library cannot load",
      'id="fallback"' in html and "maplibregl" in html)
check("athlete cap is enforceable", MAX_REPLAY_ATHLETES <= len(REPLAY_COLOURS))

# Parse the component's JavaScript for real, rather than eyeballing it.
script = re.search(r"<script>\s*(\(function \(\).*?)</script>", html, re.S)
check("the inline script block is found", script is not None)
node = shutil.which("node")
if node and script:
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
        fh.write(script.group(1))
        path = fh.name
    proc = subprocess.run([node, "--check", path], capture_output=True, text=True)
    check("component JavaScript parses", proc.returncode == 0,
          proc.stderr.strip()[:400])
else:
    print("  SKIP  component JavaScript parse (node not available)")

# Guard the ordering trap: render() touches `scrub`, which is a const declared
# further down. If render is ever called before that line runs, it throws a
# temporal-dead-zone ReferenceError at load and the player is blank.
body = script.group(1) if script else ""
decl = body.find("const scrub =")
final_calls = body.rfind("render(true);")
check("scrub is declared before the initial render call",
      0 < decl < final_calls, f"decl at {decl}, first render at {final_calls}")

print("\n" + "=" * 62)
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S): " + "; ".join(FAILURES))
    raise SystemExit(1)
print("All replay checks passed.")
