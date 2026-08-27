# Catapult 10 Hz Velocity Spike Finder

A Streamlit app that scans Catapult OpenField 10 Hz sensor streams across a date
range and reports every velocity spike — tagged with the **activity** and the
**device number** it came from.

```
GET /api/v6/activities
GET /api/v6/activities/{activity_id}/athletes
GET /api/v6/activities/{activity_id}/athletes/{athlete_id}/sensor
```

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Paste your OpenField API token into the sidebar. It lives in the session only —
nothing is written to disk, and the token is sent only to the Catapult host you
select (AU by default).

## Deploying to Streamlit Community Cloud

Point the app at `app.py` and make sure **all six modules plus
`requirements.txt` are at the repo root**: `app.py`, `viz.py`, `replay.py`,
`catapult_api.py`, `spike_detect.py`, `requirements.txt`. A missing `viz.py` or
`replay.py` shows up as `ModuleNotFoundError` on boot — the app is not a single
file.

**Read this before you add your token to secrets.** Community Cloud apps are
**public by default**: anyone with the URL can open the app. If you put a
working Catapult token in app secrets, anyone who finds that URL can pull your
organisation's athlete data through it. Either set the app to private and
invite viewers by email, or leave secrets empty and have each person paste
their own token into the sidebar. If you do use secrets:

```toml
# .streamlit/secrets.toml  — never commit this file
CATAPULT_TOKEN = "your-token"
CATAPULT_REGION = "Australia (connect-au)"
```

**Memory.** The community tier gives you roughly 1 GB, and a scan that dies
partway through with *no error message* is the signature of being killed by the
OS — the kernel sends SIGKILL, so there is no Python traceback to find.

The scan used to leak, badly. The obvious fan-out pattern

```python
futures = {pool.submit(fetch, job): job for job in jobs}
for future in as_completed(futures):
    ...
```

holds every `Future` for the whole run, and a completed `Future` keeps a
reference to its own result — so every fetched 10 Hz frame stayed resident
until the scan finished. Measured peak over 40 athlete-activities: **347 MB,
growing linearly** with the number of jobs. `stream_completed()` in
`catapult_api.py` pops each Future out of the pending map before yielding, so
frames are collected as the loop moves on: **~103 MB, flat**, regardless of how
many jobs there are.

Two smaller savings at the source, in `CatapultClient.sensor()`: the nine
metadata fields are one value repeated per sample, so they are stored as
categoricals (0.49 MB per athlete-activity instead of 5.51 MB), and numeric
columns are downcast to float32 — except `lat`/`long`, where it would cost
about a metre, and `ts`, which float32 cannot even represent.

If you still hit the ceiling, three levers in order of bluntness: trim the
activity multiselect, set *Max athletes per activity*, or untick **Keep traces
for chart / map / replay** in the sidebar. Traces are what feed the trace, map
and replay tabs (~1.5 MB per athlete-activity retained); with them off the
tables, leaderboard and CSV exports all still work. The scan notes report peak
memory after every run.

**Python version.** 3.9 or newer. The pinned floors in `requirements.txt` are
verified, not guessed: `st.plotly_chart(width=...)` does not exist before
Streamlit 1.52, and `use_container_width` has been removed from current
releases, so there is no older version that runs this app.

## What it flags

Three independent detectors run over every stream:

**1. Over the speed line (default 35 km/h).** Contiguous runs above the
threshold, one row per effort, with peak and mean speed, duration, distance
covered, and the steepest acceleration inside the effort. The minimum-samples
setting defaults to **1**, so a single-sample spike is never silently hidden —
raise it to 2+ (0.2 s at 10 Hz) if you only want sustained running.

**2. Suspect GPS/LPS artifacts.** Samples that are physically implausible:

- implied acceleration between two 10 Hz samples above ~12 m/s² (elite sprint
  acceleration peaks near 10–11), or deceleration below −15 m/s²
- an isolated peak more than 8 km/h above the local 11-sample median — a jump
  the surrounding samples do not support
- optional corroboration from `pq` (positional quality) and `hdop` when present

These are **data quality**, not efforts. The app also aggregates them by device,
so a unit throwing them repeatedly is easy to spot and pull from the field.

**3. Statistical outliers.** Robust z-score (median/MAD, not mean/SD, so a
cluster of spikes can't hide itself by inflating the spread) against that
athlete's own moving samples in that session. Standing samples are excluded or
the distribution collapses to zero and every stride looks extreme.

## The column worth trusting

Every stream reports both `peak_kmh` (highest raw sample) and
**`clean_peak_kmh`** — the highest sample that survived artifact screening. When
those two disagree sharply, the raw peak is a positioning error. That's the
number to use for max-velocity reporting.

## Outputs

- **Over 35 km/h** — efforts table, sorted by peak, CSV download
- **Athlete leaderboard** — per stream and best-of-each-athlete across the range
- **Suspect artifacts** — flagged samples plus a by-device rollup
- **Statistical outliers** — z-scored samples
- **Velocity trace** — interactive 10 Hz plot with the threshold line, efforts
  shaded, artifacts as red ×, outliers as orange rings, and a zoom to the
  fastest 20 seconds
- **Session map** — where the session actually happened, from `lat`/`long`

## The map

Plots the GPS path on a basemap, auto-framed to the trace, with the venue
centre, the ground area covered, and a Google Maps link for confirming which
pitch it was.

Two views. *Whole session* draws every athlete in recessive grey — the shape of
the venue — and lets you pick **up to three** to highlight in colour. That cap
is deliberate: on an overlapping plot any two traces can end up adjacent, and
past three hues a palette can't hold colourblind separation. Twenty coloured
squiggles on one pitch is unreadable anyway. *One athlete* colours that
athlete's path by speed on a single-hue ramp fixed to the activity's range, so
two athletes' maps mean the same thing rather than each auto-scaling to its own
maximum.

Spike markers sit on top: green for the peak of an effort over the line, red for
a suspect artifact. This is where positioning errors become obvious — a genuine
sprint stays on the pitch, while a 58 km/h "sprint" is usually a fix that
teleported a few hundred metres into the car park and back.

A **Map / Satellite** toggle sits above the plot. Map is a muted grey basemap
so the data reads on top of it; Satellite is Esri World Imagery, the one for
confirming which pitch a session was actually on. No API key is needed for
either.

Satellite uses a **custom MapLibre style**, not plotly's built-in `"satellite"`.
The built-in one is unusable at pitch scale: its global Esri imagery *layer*
carries `maxzoom: 16`, and a MapLibre layer stops drawing at its maxzoom rather
than upscaling, so past zoom 16 the imagery vanishes and leaves the style's
near-white background. The only layer that continues past 16 is a
Catalonia-only orthophoto service. Since a pitch auto-frames near zoom 18, the
built-in style opens blank anywhere outside Catalonia. The custom style points
at the same Esri source with no layer-level cap and a source `maxzoom` of 19,
so MapLibre upscales the deepest available tile instead of requesting tiles
that don't exist — imagery goes soft when you zoom right in, never blank.

Esri's World Imagery service is public and used here with attribution. If this
ends up in anything customer-facing, check Esri's terms for your use.

Switching to Satellite re-styles the overlay, because imagery is a mid-tone,
busy, mostly-green surface rather than a pale one:

- the speed ramp drops its darkest steps — near-black blue vanishes against
  grass exactly as pale blue vanishes on a white basemap — and runs mid blue
  (slow) to near-white blue (fast)
- the recessive path colour goes light instead of dark
- spike markers gain a white halo, drawn as a larger marker underneath, since
  plotly's map traces have no marker outline
- legend and colourbar text go white on a translucent dark backdrop

Indoor LPS sessions have no satellite fix, only local `x`/`y` pitch
coordinates. The map tab detects that and draws the pitch-relative layout
instead, at a 1:1 aspect ratio.

## Replay

Plays the session back on the map: dots move, trails follow, and a dot flares
red the instant it crosses the line. Watching what an athlete does either side
of a flagged sample is the fastest way to separate a real sprint from a
positioning error.

- **Transport** — play/pause, 0.5× to 16×, space bar, arrow keys nudge a second
- **Timeline** — a speed sparkline with the threshold line, spike ticks and a
  playhead. Click or drag anywhere on it to seek.
- **Spike jump** — step between flagged samples; each lands two seconds early
  so you see the approach, not just the instant
- **Up to six athletes** at once, each with a name chip so identity never rests
  on colour alone
- **Trail** length adjustable 0–60 s, **Follow** keeps the camera centred

### How it works, and why

Playback runs entirely in the browser as an embedded MapLibre component.
Driving it from Python would mean a Streamlit rerun per frame — a server
round-trip every 1/25th of a second — which no amount of tuning makes smooth.
Python's only job is to hand the component a compact payload.

Some consequences worth knowing:

- Tracks are **resampled onto a uniform time grid** so the browser can index
  straight into the arrays. A GPS dropout is emitted as `null` rather than
  interpolated, because interpolating would draw a straight line across the
  pitch and read as real movement; the athlete's dot simply disappears for the
  duration.
- Coordinates travel as **integer micro-degree offsets** from a shared origin
  (~0.11 m) and speed as tenths of a km/h — about a third the bytes of raw
  floats, which matters with six athletes of a long session in one page.
- Playback rate **scales down from 10 Hz** as athletes and duration grow, since
  the component interpolates between samples anyway and the payload is the real
  constraint. It never drops below 2 Hz. The rate in use is printed under the
  player.
- The replay **frames on a position quantile**, not the full extent — one
  teleported fix would otherwise shrink the pitch to a postage stamp. The
  outlier is still plotted, just outside the opening viewport.
- The timeline's vertical scale is a **robust maximum**, so an artifact spike
  clips off the top rather than squashing every real stride onto the floor of
  the chart. Clipped samples still get a tick on the spike rail.

MapLibre GL is fetched from `unpkg.com`. If that's blocked the component says
so plainly instead of sitting blank, and the static Session map tab is
unaffected — it renders through Streamlit.

## Notes on the data

Catapult returns 10 Hz velocity as `v` (smoothed) and `rv` (raw), both in
**m/s**; the sidebar lets you switch channels. Raw velocity is where positioning
artifacts show up most clearly — the smoothed channel has already filtered some
away. Units are auto-detected (a session peak above 25 in the raw numbers is
read as km/h, since 25 m/s ≈ 90 km/h) and can be forced.

Time comes from `ts` (unix seconds) + `cs` (hundredths within that second), with
fallbacks to a synthetic 10 Hz axis if either is absent.

Device numbers come from the sensor payload's `device_id`, falling back to the
activity's athlete list.

The v6 API has no reliable server-side date filter, so the app pulls the full
activity list once and filters client-side. 10 Hz pulls are heavy — one request
per athlete per activity — so trim the activity multiselect and use the parallel
request slider (4 is a safe default; raise it carefully, the API rate-limits).

## Tests

No live token required — both suites run against synthetic data and a stub
OpenField server.

```bash
python test_spike_detect.py   # detectors vs traces with planted spikes
python test_replay.py         # resampling, encoding, and the player document
python test_app.py            # full UI flow via streamlit's AppTest harness
```

`test_replay.py` also runs `node --check` over the component's JavaScript when
node is available, so a syntax error can't ship as a silently blank player.

`test_app.py` plants known peaks on five athlete-activity streams (a real 36.8
km/h sprint, a 58 km/h single-sample glitch, and sessions topping out at 28 and
31 km/h) and asserts the app flags exactly the right ones, attributes each to
the right device, and drops the glitch out of `clean_peak_kmh`. It also lays
those streams out on a real pitch so the map maths is checked against a known
centre and a known ground span, including a regression test on the projection:
MapLibre defines zoom against 512 px tiles, and computing it against 256 frames
the trace one level too tight and runs it off every edge.
