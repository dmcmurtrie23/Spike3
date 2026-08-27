"""
End-to-end check of the Streamlit app against a stub OpenField server.

Drives the real UI via streamlit's AppTest harness: token in, activities
loaded, date range set, scan run, results asserted. No live token needed.

Run:  python test_app.py
"""

from __future__ import annotations

import datetime as dt
import math
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

import catapult_api

FAILURES: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        FAILURES.append(label)


# ---------------------------------------------------------------------------
# Stub OpenField server: 2 activities, 3 athletes, planted spikes
# ---------------------------------------------------------------------------

BASE_TS = 1700000000  # 2023-11-14 UTC
KMH = 1 / 3.6

ACTIVITIES = [
    {"id": "act-1", "name": "Wed Main Session", "start_time": BASE_TS,
     "end_time": BASE_TS + 5400, "athlete_count": 3},
    {"id": "act-2", "name": "Sat Match", "start_time": BASE_TS + 259200,
     "end_time": BASE_TS + 264600, "athlete_count": 2},
]

ATHLETES = {
    "act-1": [
        {"id": "ath-1", "first_name": "Sam", "last_name": "Kerr", "jersey": 20,
         "device_id": 14231},
        {"id": "ath-2", "first_name": "Ellie", "last_name": "Carpenter", "jersey": 21,
         "device_id": 14232},
        {"id": "ath-3", "first_name": "Steph", "last_name": "Catley", "jersey": 7,
         "device_id": 14233},
    ],
    "act-2": [
        {"id": "ath-1", "first_name": "Sam", "last_name": "Kerr", "jersey": 20,
         "device_id": 14231},
        {"id": "ath-2", "first_name": "Ellie", "last_name": "Carpenter", "jersey": 21,
         "device_id": 14232},
    ],
}

# Planted ground truth, in km/h:
#   ath-1 / act-1 : real sprint to 36.8       -> should appear over 35
#   ath-2 / act-1 : single-sample 58 glitch   -> over 35 AND artifact
#   ath-3 / act-1 : tops out at 28.0          -> should NOT appear over 35
#   ath-1 / act-2 : real sprint to 37.5       -> over 35
#   ath-2 / act-2 : tops out at 31.0          -> should NOT appear
PLANT = {
    ("act-1", "ath-1"): {"peak": 36.8, "glitch": None},
    ("act-1", "ath-2"): {"peak": 24.0, "glitch": 58.0},
    ("act-1", "ath-3"): {"peak": 28.0, "glitch": None},
    ("act-2", "ath-1"): {"peak": 37.5, "glitch": None},
    ("act-2", "ath-2"): {"peak": 31.0, "glitch": None},
}
DEVICE_OF = {"ath-1": 14231, "ath-2": 14232, "ath-3": 14233}


# A pitch at AAMI Park, Melbourne. Traces are laid out inside it so the map
# tab has real coordinates to draw and a known centre to check against.
PITCH_LAT, PITCH_LON = -37.82500, 144.98350
PITCH_HALF_LAT = 0.00047   # ~105 m long
PITCH_HALF_LON = 0.00039   # ~68 m wide at this latitude


def make_stream(activity_id: str, athlete_id: str) -> list[dict]:
    spec = PLANT[(activity_id, athlete_id)]
    rng = np.random.default_rng(abs(hash((activity_id, athlete_id))) % 2**31)
    n = 6000  # 10 minutes at 10 Hz
    t = np.arange(n) / 10.0
    v_kmh = np.clip(9 + 2.5 * np.sin(t / 30.0) + rng.normal(0, 0.3, n), 0, None)

    centre, rise = 300.0, 2.0
    window = (t > centre - 4) & (t < centre + 4)
    shape = np.exp(-((t[window] - centre) ** 2) / (2 * (rise / 2) ** 2))
    v_kmh[window] = np.maximum(v_kmh[window], spec["peak"] * shape)

    # A looping path that stays inside the pitch, offset per athlete.
    phase = (abs(hash(athlete_id)) % 100) / 100.0 * 2 * np.pi
    lat = PITCH_LAT + PITCH_HALF_LAT * 0.8 * np.sin(t / 45.0 + phase)
    lon = PITCH_LON + PITCH_HALF_LON * 0.8 * np.cos(t / 60.0 + phase)

    if spec["glitch"]:
        v_kmh[4000] = spec["glitch"]
        # A speed glitch is a position glitch: throw the fix ~400 m off pitch.
        lat[4000] += 0.0036

    return [
        {
            "ts": int(BASE_TS + int(x)),
            "cs": int(round((x % 1) * 100)),
            "v": float(v * KMH),
            "rv": float(v * KMH),
            "o": float(i * 0.9),
            "pq": 95.0,
            "lat": float(la),
            "long": float(lo),
        }
        for i, (x, v, la, lo) in enumerate(zip(t, v_kmh, lat, lon))
    ]


class Stub(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        parts = self.path.split("?")[0].rstrip("/").split("/")
        try:
            if parts[-1] == "activities":
                body = ACTIVITIES
            elif parts[-1] == "athletes":
                body = ATHLETES[parts[-2]]
            elif parts[-1] == "sensor":
                activity_id, athlete_id = parts[-4], parts[-2]
                body = [
                    {
                        "athlete_id": athlete_id,
                        "device_id": DEVICE_OF[athlete_id],
                        "activity_id": activity_id,
                        "stream_type": "gps",
                        "data": make_stream(activity_id, athlete_id),
                    }
                ]
            else:
                self.send_response(404)
                self.end_headers()
                return
        except (KeyError, IndexError):
            self.send_response(404)
            self.end_headers()
            return

        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


server = HTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=server.serve_forever, daemon=True).start()
stub_base = f"http://127.0.0.1:{server.server_port}/api/v6"

# Point the app's default region at the stub. app.py binds the same dict
# object, so mutating it here is enough.
catapult_api.REGIONS["Australia (connect-au)"] = stub_base

from streamlit.testing.v1 import AppTest  # noqa: E402  (after the patch)

print("\n[1] App boots without a token")
at = AppTest.from_file("app.py", default_timeout=120)
at.run()
check("no exception on first render", not at.exception, str(at.exception))
check("prompts for a token", any("token" in m.value.lower() for m in at.info),
      str([m.value for m in at.info]))

print("\n[2] Token in, activities loaded, date range set")
at.text_input[0].set_value("test-token").run()
check("no exception after token", not at.exception, str(at.exception))

local_day = dt.datetime.fromtimestamp(BASE_TS, dt.timezone.utc).astimezone().date()
at.date_input[0].set_value((local_day - dt.timedelta(days=2),
                            local_day + dt.timedelta(days=6))).run()

load = [b for b in at.button if "Load activities" in b.label]
check("load button present", len(load) == 1, str([b.label for b in at.button]))
load[0].click().run()
check("no exception after loading activities", not at.exception, str(at.exception))
check("both stub activities in range",
      any("2 in range" in m.value for m in at.metric),
      str([(m.label, m.value) for m in at.metric]))

print("\n[3] Scan runs")
scan = [b for b in at.button if b.label == "Run scan"]
check("scan button present", len(scan) == 1, str([b.label for b in at.button]))
scan[0].click().run()
check("no exception during scan", not at.exception, str(at.exception))

state = at.session_state
results = state["results"]
check("results captured in session state", results is not None)

summary = results["summary"]
efforts = results["efforts"]
artifacts = results["artifacts"]

check("all 5 athlete-activity streams analysed", len(summary) == 5, f"{len(summary)} rows")
check("every stream carries a device number",
      summary["device_id"].notna().all() and summary["device_id"].nunique() == 3,
      str(sorted(summary['device_id'].unique().tolist())))
check("every stream carries an activity name",
      set(summary["activity_name"]) == {"Wed Main Session", "Sat Match"},
      str(set(summary['activity_name'])))

print("\n[4] The right streams were flagged")
over = set(zip(summary.loc[summary["over_threshold"], "activity_name"],
               summary.loc[summary["over_threshold"], "device_id"]))
check("Kerr's Wed sprint flagged", ("Wed Main Session", 14231) in over, str(over))
check("Kerr's Sat sprint flagged", ("Sat Match", 14231) in over, str(over))
check("Carpenter's Wed glitch flagged", ("Wed Main Session", 14232) in over, str(over))
check("Catley's 28 km/h session NOT flagged",
      ("Wed Main Session", 14233) not in over, str(over))
check("Carpenter's 31 km/h match NOT flagged",
      ("Sat Match", 14232) not in over, str(over))

check("efforts table names activity and device",
      {"activity_name", "device_id", "peak_kmh"} <= set(efforts.columns),
      str(list(efforts.columns)[:8]))
peak_row = efforts.sort_values("peak_kmh", ascending=False).iloc[0]
check("fastest effort is the 58 km/h glitch on device 14232",
      abs(peak_row["peak_kmh"] - 58.0) < 0.1 and peak_row["device_id"] == 14232,
      f"{peak_row['peak_kmh']} on {peak_row['device_id']}")

print("\n[5] Artifact separation")
check("glitch caught by the artifact detector", not artifacts.empty)
check("artifact is on device 14232",
      set(artifacts["device_id"]) == {14232}, str(set(artifacts["device_id"])))
kerr_wed = summary[(summary["device_id"] == 14231)
                   & (summary["activity_name"] == "Wed Main Session")].iloc[0]
check("Kerr's real sprint survives artifact screening",
      abs(kerr_wed["clean_peak_kmh"] - 36.8) < 0.5, str(kerr_wed["clean_peak_kmh"]))
carp_wed = summary[(summary["device_id"] == 14232)
                   & (summary["activity_name"] == "Wed Main Session")].iloc[0]
check("Carpenter's clean peak drops back under 35 once the glitch is screened",
      carp_wed["peak_kmh"] > 50 and carp_wed["clean_peak_kmh"] < 35,
      f"raw {carp_wed['peak_kmh']} / clean {carp_wed['clean_peak_kmh']}")

print("\n[6] Tabs and traces render")
check("traces retained for the chart", len(state["traces"]) == 5,
      str(len(state['traces'])))
check("units auto-detected as m/s", state["units_used"] == "m/s",
      str(state['units_used']))
check("read the smoothed velocity column", state["velocity_col_used"] == "v",
      str(state['velocity_col_used']))
check("download buttons rendered", len(at.button) >= 2)
check("no exception after full render", not at.exception, str(at.exception))

print("\n[7] Session map")
import viz as app_module  # helpers live in viz.py, importable without running the app

check("position columns retained on traces",
      all({"lat", "long"} <= set(tr.columns) for tr in state["traces"].values()))

sample_trace = next(iter(state["traces"].values()))
fixes = app_module.gps_fixes(sample_trace)
check("gps_fixes keeps the real fixes", len(fixes) > 5000, str(len(fixes)))

view = app_module.view_for_bounds(fixes["lat"], fixes["long"])
check("map centres on the pitch",
      abs(view["lat"] - PITCH_LAT) < 0.005 and abs(view["lon"] - PITCH_LON) < 0.005,
      f"{view['lat']:.5f}, {view['lon']:.5f}")
check("zoom is pitch-scale, not world or street-level",
      15 <= view["zoom"] <= 19, str(round(view["zoom"], 2)))

w, h = app_module.span_metres(fixes["lat"], fixes["long"])
check("area span is pitch-sized", 40 <= w <= 200 and 40 <= h <= 200, f"{w} x {h} m")

# Regression: MapLibre zoom is defined against 512 px tiles. Computing it
# against 256 gives a zoom one level too tight and the trace runs off every
# edge. Assert the framed ground area actually contains the trace.
VIEW_W, VIEW_H = 760, 520
res = 78271.517 * math.cos(math.radians(view["lat"])) / (2 ** view["zoom"])
framed_w, framed_h = VIEW_W * res, VIEW_H * res
check("the framed area contains the trace",
      framed_w >= w and framed_h >= h,
      f"frame {framed_w:.0f}x{framed_h:.0f} m vs trace {w}x{h} m")
check("the frame is not zoomed needlessly far out",
      framed_w <= 4 * w and framed_h <= 4 * h,
      f"frame {framed_w:.0f}x{framed_h:.0f} m vs trace {w}x{h} m")

# Null island and NaN rows must be discarded, not plotted off West Africa.
import pandas as _pd  # noqa: E402
junk = _pd.DataFrame({"lat": [0.0, np.nan, -37.825, 91.0],
                      "long": [0.0, 144.9, 144.9835, 144.9],
                      "v_kmh": [1.0, 2.0, 3.0, 4.0],
                      "sample_index": [0, 1, 2, 3]})
kept = app_module.gps_fixes(junk)
check("null island, NaN and out-of-range fixes dropped",
      len(kept) == 1 and abs(kept.iloc[0]["lat"] + 37.825) < 1e-9, str(len(kept)))

# The teleported glitch sample must be locatable for the artifact marker.
glitch_key = [k for k in state["traces"] if "ath-2" in k and "act-1" in k][0]
glitch_trace = app_module.gps_fixes(state["traces"][glitch_key])
art = artifacts[artifacts["athlete_id"] == "ath-2"]
located = app_module.locate_flags(art, glitch_trace, "sample_index")
check("artifact samples resolve to coordinates", not located.empty, str(len(located)))
check("the teleported fix is ~400 m off pitch",
      abs(located.iloc[0]["lat"] - (PITCH_LAT + 0.0036)) < 0.001,
      str(located.iloc[0]["lat"]))

check("efforts carry a peak sample index for map markers",
      "peak_sample_index" in efforts.columns, str(list(efforts.columns)))
eff_located = app_module.locate_flags(
    efforts[efforts["athlete_id"] == "ath-1"],
    app_module.gps_fixes(state["traces"][[k for k in state["traces"]
                                          if "ath-1" in k and "act-1" in k][0]]),
    "peak_sample_index",
)
check("effort peaks resolve to coordinates", not eff_located.empty, str(len(eff_located)))

check("map tab rendered without exception (whole-session view)",
      not at.exception, str(at.exception))
check("plotly map trace class resolved",
      app_module.map_trace_factory()[1] in ("map", "mapbox"))

# The single-athlete branch draws a different figure (speed-coloured markers
# plus a colorbar), so exercise it too.
at.radio(key="map_mode").set_value("One athlete").run()
check("single-athlete map renders", not at.exception, str(at.exception))
at.radio(key="map_basemap").set_value("Satellite").run()
check("satellite basemap renders", not at.exception, str(at.exception))

# Regression: plotly's built-in "satellite" style caps its global Esri imagery
# LAYER at maxzoom 16, and a MapLibre layer stops drawing at its maxzoom rather
# than upscaling — so above z16 the imagery vanished and left a near-white
# background. A pitch auto-frames near z18, so it opened blank. The custom
# style must not reintroduce a layer-level cap below the zooms we actually use.
sat = app_module.SATELLITE_STYLE
imagery_layers = [ly for ly in sat["layers"] if ly.get("type") == "raster"]
check("satellite style has a raster imagery layer", len(imagery_layers) == 1)
check("imagery layer has no zoom cap that blanks it at pitch scale",
      all("maxzoom" not in ly or ly["maxzoom"] >= 19 for ly in imagery_layers),
      str(imagery_layers))
check("imagery source overzooms rather than 404s",
      sat["sources"]["esri-imagery"].get("maxzoom", 0) >= 18,
      str(sat["sources"]["esri-imagery"].get("maxzoom")))
check("imagery is attributed",
      "Esri" in sat["sources"]["esri-imagery"].get("attribution", ""))
check("a pitch-scale zoom is inside the imagery's working range",
      view["zoom"] <= 19, str(round(view["zoom"], 2)))
at.radio(key="map_mode").set_value("Whole session").run()
at.multiselect(key="map_highlight").set_value(
    [k for k in at.multiselect(key="map_highlight").options][:2]
).run()
check("highlighting two athletes renders", not at.exception, str(at.exception))
at.checkbox(key="map_flags").set_value(False).run()
check("spike markers can be turned off", not at.exception, str(at.exception))

print("\n[8] Replay tab")
check("replay renders with the default single athlete",
      not at.exception, str(at.exception))
# Activity dropdowns are ordered newest-first, not by whichever scan thread
# finished first - so "Sat Match" (2 athletes) leads, deterministically.
rep_act = at.selectbox(key="rep_activity")
check("activities are ordered newest first",
      list(rep_act.options) == ["Sat Match", "Wed Main Session"],
      str(list(rep_act.options)))
check("map tab orders activities the same way",
      list(at.selectbox(key="map_activity").options)
      == ["Sat Match", "Wed Main Session"],
      str(list(at.selectbox(key="map_activity").options)))

rep = at.multiselect(key="rep_athletes")
check("replay offers the GPS athletes in the selected activity",
      len(rep.options) == 2, str(rep.options))
check("replay defaults to one athlete", len(rep.value) == 1, str(rep.value))

rep.set_value(list(rep.options)).run()
check("multiple athletes replay together", not at.exception, str(at.exception))

at.selectbox(key="rep_activity").set_value("Wed Main Session").run()
check("switching activity re-renders the replay", not at.exception, str(at.exception))
check("the three-athlete session offers three",
      len(at.multiselect(key="rep_athletes").options) == 3,
      str(at.multiselect(key="rep_athletes").options))
at.radio(key="rep_basemap").set_value("Map").run()
check("replay basemap switch renders", not at.exception, str(at.exception))
at.multiselect(key="rep_athletes").set_value([]).run()
check("empty athlete selection is handled", not at.exception, str(at.exception))

server.shutdown()

print("\n" + "=" * 62)
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S): " + "; ".join(FAILURES))
    raise SystemExit(1)
print("All app checks passed.")
