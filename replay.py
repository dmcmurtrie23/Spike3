"""
Session replay component: athletes moving on the map against a scrubbable
timeline.

This has to run entirely in the browser. Driving playback from Python would
mean a Streamlit rerun per frame — a server round-trip for every 1/25th of a
second — so the whole player is emitted as a self-contained HTML document and
embedded with st.components.v1.html. Python's job is to hand it a compact
payload; everything after that is client-side.

MapLibre GL is loaded from a CDN. If the page can't reach it the component
says so rather than sitting blank, and the static Session map tab still works.
"""

from __future__ import annotations

import json

MAPLIBRE_JS = "https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"
MAPLIBRE_CSS = "https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css"


_TEMPLATE = r"""
<link href="__CSS__" rel="stylesheet" />
<script src="__JS__"></script>
<style>
  :root { color-scheme: __SCHEME__; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 13px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI",
         Roboto, Helvetica, Arial, sans-serif; color: __INK__; }
  #wrap { position: relative; width: 100%; }
  #map { width: 100%; height: __MAPH__px; border-radius: 8px; overflow: hidden;
         background: __SURFACE2__; }
  #fallback { display: none; padding: 24px; text-align: center;
              background: __SURFACE2__; border-radius: 8px; height: __MAPH__px; }
  /* The HUD floats over the map, which may be dark satellite imagery or a
     pale basemap, so it carries its own dark backdrop and light text rather
     than inheriting the page theme. */
  #hud { position: absolute; top: 10px; left: 10px; padding: 8px 10px;
         background: rgba(20,20,18,.78); color: #ffffff; border-radius: 6px;
         pointer-events: none; font-variant-numeric: tabular-nums;
         max-width: 46%; }
  #hud .clock { font-size: 17px; font-weight: 600; letter-spacing: .01em; }
  #hud .row { display: flex; align-items: center; gap: 6px; margin-top: 4px; }
  #hud .sw { width: 9px; height: 9px; border-radius: 50%; flex: 0 0 auto; }
  #hud .nm { opacity: .85; }
  #hud .kmh { margin-left: auto; font-weight: 600; }
  #hud .hot { color: #ff8a80; }

  .dot-wrap { display: flex; align-items: center; gap: 5px; transform: translateY(-1px); }
  .dot { width: 13px; height: 13px; border-radius: 50%;
         border: 2px solid rgba(255,255,255,.95);
         box-shadow: 0 0 0 1px rgba(0,0,0,.35); transition: none; }
  .dot.hot { width: 19px; height: 19px; border-color: #ffffff;
             box-shadow: 0 0 0 2px #d03b3b, 0 0 10px 2px rgba(208,59,59,.7); }
  .chip { font-size: 11px; font-weight: 600; padding: 1px 5px; border-radius: 4px;
          background: rgba(20,20,18,.72); color: #fff; white-space: nowrap;
          text-shadow: 0 1px 2px rgba(0,0,0,.6); }

  #timeline { width: 100%; height: 74px; display: block; margin-top: 10px;
              cursor: pointer; border-radius: 6px; background: __SURFACE2__; }
  #scrub { width: 100%; margin: 4px 0 0; accent-color: __ACCENT__; }
  #bar { display: flex; align-items: center; gap: 10px; margin-top: 6px;
         flex-wrap: wrap; }
  button, select { font: inherit; color: __INK__; background: __SURFACE2__;
    border: 1px solid __BORDER__; border-radius: 6px; padding: 5px 10px;
    cursor: pointer; }
  button:hover, select:hover { border-color: __ACCENT__; }
  button:disabled { opacity: .45; cursor: default; }
  #play { min-width: 74px; font-weight: 600; }
  .grow { flex: 1 1 auto; }
  label.chk { display: flex; align-items: center; gap: 5px; cursor: pointer;
              user-select: none; }
  .muted { opacity: .7; }
</style>

<div id="wrap">
  <div id="map"></div>
  <div id="fallback">
    <p><strong>The map library could not be loaded.</strong></p>
    <p class="muted">The replay needs <code>unpkg.com</code> to fetch MapLibre GL.
    If your network blocks it, the static <em>Session map</em> tab still works —
    it renders through Streamlit rather than fetching a library here.</p>
  </div>
  <div id="hud"><div class="clock">--:--</div><div id="hudrows"></div></div>
</div>

<canvas id="timeline"></canvas>
<input type="range" id="scrub" min="0" max="1000" value="0" step="1" />
<div id="bar">
  <button id="play">▶ Play</button>
  <button id="prev" title="Previous flagged spike">⏮ Spike</button>
  <button id="next" title="Next flagged spike">Spike ⏭</button>
  <select id="rate" title="Playback speed">
    <option value="0.5">0.5×</option>
    <option value="1" selected>1×</option>
    <option value="2">2×</option>
    <option value="4">4×</option>
    <option value="8">8×</option>
    <option value="16">16×</option>
  </select>
  <label class="chk"><input type="checkbox" id="follow" /> Follow</label>
  <label class="chk">Trail
    <input type="range" id="trail" min="0" max="60" step="5" value="15"
           style="width:90px" />
    <span id="trailv" class="muted">15s</span>
  </label>
  <span class="grow"></span>
  <span id="hint" class="muted">Space plays · ← → nudge 1s · drag the timeline</span>
</div>

<script>
(function () {
  const D = __PAYLOAD__;

  if (typeof maplibregl === "undefined") {
    document.getElementById("map").style.display = "none";
    document.getElementById("hud").style.display = "none";
    document.getElementById("fallback").style.display = "block";
    ["play","prev","next","rate","follow","trail","scrub"].forEach(function (id) {
      const el = document.getElementById(id); if (el) el.disabled = true;
    });
    return;
  }

  // ---- state ------------------------------------------------------------
  let t = 0;                     // seconds from session start
  let playing = false;
  let rate = 1;
  let trailSec = 15;
  let follow = false;
  let lastFrame = null;

  const DUR = D.duration;
  const A = D.athletes;

  // ---- map --------------------------------------------------------------
  const map = new maplibregl.Map({
    container: "map",
    style: D.style,
    center: [D.centre.lon, D.centre.lat],
    zoom: D.centre.zoom,
    attributionControl: { compact: true },
    dragRotate: false,
    pitchWithRotate: false,
  });
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
  map.addControl(new maplibregl.ScaleControl({ maxWidth: 110, unit: "metric" }));

  // One DOM marker per athlete: a coloured dot plus a name chip. The chip is
  // what actually identifies the athlete, so colour is a secondary cue and
  // more than three movers stays readable.
  const markers = A.map(function (a) {
    const wrap = document.createElement("div");
    wrap.className = "dot-wrap";
    const dot = document.createElement("div");
    dot.className = "dot";
    dot.style.background = a.colour;
    const chip = document.createElement("div");
    chip.className = "chip";
    chip.textContent = a.short;
    wrap.appendChild(dot); wrap.appendChild(chip);
    const m = new maplibregl.Marker({ element: wrap, anchor: "left" })
      .setLngLat([D.centre.lon, D.centre.lat]);
    return { marker: m, dot: dot, wrap: wrap, added: false };
  });

  function emptyFC() { return { type: "FeatureCollection", features: [] }; }

  map.on("load", function () {
    map.addSource("trails", { type: "geojson", data: emptyFC() });
    map.addLayer({
      id: "trails", type: "line", source: "trails",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": ["get", "colour"],
        "line-width": 2.5,
        "line-opacity": 0.85,
      },
    });
    map.addSource("spikes", { type: "geojson", data: D.spikeGeo });
    map.addLayer({
      id: "spikes-halo", type: "circle", source: "spikes",
      paint: { "circle-radius": 7, "circle-color": "#ffffff", "circle-opacity": .9 },
    });
    map.addLayer({
      id: "spikes", type: "circle", source: "spikes",
      paint: { "circle-radius": 4.5, "circle-color": ["get", "colour"] },
    });
    markers.forEach(function (m) { m.marker.addTo(map); m.added = true; });
    render(true);
  });

  // ---- sampling ---------------------------------------------------------
  // Every athlete sits on a uniform grid, so a position is a direct index
  // plus a linear interpolation - no searching, which is what keeps this
  // smooth while scrubbing.
  function sample(a, tAbs) {
    const x = (tAbs - a.t0) / a.dt;
    if (x < 0 || x > a.lat.length - 1) return null;
    const i = Math.floor(x), f = x - i;
    const j = Math.min(i + 1, a.lat.length - 1);
    if (a.lat[i] === null || a.lat[j] === null) return null;   // GPS dropout
    return {
      lat: a.baseLat + (a.lat[i] + (a.lat[j] - a.lat[i]) * f) / 1e6,
      lon: a.baseLon + (a.lon[i] + (a.lon[j] - a.lon[i]) * f) / 1e6,
      v: (a.v[i] + (a.v[j] - a.v[i]) * f) / 10,
    };
  }

  function trailFor(a, tAbs) {
    // Split at dropouts so the line never jumps across a gap.
    const end = Math.floor((tAbs - a.t0) / a.dt);
    const start = Math.max(0, end - Math.round(trailSec / a.dt));
    const segs = []; let cur = [];
    for (let i = start; i <= Math.min(end, a.lat.length - 1); i++) {
      if (a.lat[i] === null) {
        if (cur.length > 1) segs.push(cur);
        cur = [];
      } else {
        cur.push([a.baseLon + a.lon[i] / 1e6, a.baseLat + a.lat[i] / 1e6]);
      }
    }
    if (cur.length > 1) segs.push(cur);
    return segs;
  }

  // ---- render -----------------------------------------------------------
  const hudRows = document.getElementById("hudrows");
  const clockEl = document.querySelector("#hud .clock");
  A.forEach(function (a) {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = '<span class="sw" style="background:' + a.colour + '"></span>' +
      '<span class="nm"></span><span class="kmh">—</span>';
    row.querySelector(".nm").textContent = a.name;
    hudRows.appendChild(row);
  });

  function fmt(sec) {
    sec = Math.max(0, sec);
    const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
    return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
  }

  function render(moveCamera) {
    const tAbs = D.originT + t;
    const feats = [];
    const centres = [];
    A.forEach(function (a, k) {
      const s = sample(a, tAbs);
      const row = hudRows.children[k];
      const mk = markers[k];
      if (!s) {
        mk.wrap.style.display = "none";
        row.querySelector(".kmh").textContent = "—";
        row.querySelector(".kmh").classList.remove("hot");
        return;
      }
      mk.wrap.style.display = "flex";
      mk.marker.setLngLat([s.lon, s.lat]);
      const hot = s.v > D.threshold;
      mk.dot.classList.toggle("hot", hot);
      const kmh = row.querySelector(".kmh");
      kmh.textContent = s.v.toFixed(1) + " km/h";
      kmh.classList.toggle("hot", hot);
      centres.push([s.lon, s.lat]);
      trailFor(a, tAbs).forEach(function (seg) {
        feats.push({
          type: "Feature", properties: { colour: a.colour },
          geometry: { type: "LineString", coordinates: seg },
        });
      });
    });

    if (map.getSource("trails")) {
      map.getSource("trails").setData({ type: "FeatureCollection", features: feats });
    }
    if (follow && centres.length && (moveCamera || playing)) {
      let lon = 0, lat = 0;
      centres.forEach(function (c) { lon += c[0]; lat += c[1]; });
      map.easeTo({ center: [lon / centres.length, lat / centres.length],
                   duration: 220, essential: true });
    }

    clockEl.textContent = fmt(t) + " / " + fmt(DUR);
    scrub.value = String(Math.round((t / DUR) * 1000));
    drawTimeline();
  }

  // ---- timeline canvas --------------------------------------------------
  const cv = document.getElementById("timeline");
  const ctx = cv.getContext("2d");

  function sizeCanvas() {
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.max(320, cv.clientWidth) * dpr;
    cv.height = 74 * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawTimeline();
  }

  function drawTimeline() {
    const w = cv.clientWidth || 640, h = 74;
    const pad = 6, plotH = h - 22;
    ctx.clearRect(0, 0, w, h);

    const vmax = Math.max(D.threshold * 1.15, D.vmax);
    const xOf = function (sec) { return (sec / DUR) * w; };
    // Clamped: vmax is a robust ceiling, so an artifact spike deliberately
    // clips off the top rather than flattening every real stride against the
    // floor. The clipped sample still gets a tick on the spike rail.
    const yOf = function (v) {
      return Math.max(pad - 1, pad + plotH - (v / vmax) * plotH);
    };

    // threshold line, labelled
    ctx.strokeStyle = "__THRESH__"; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(0, yOf(D.threshold)); ctx.lineTo(w, yOf(D.threshold));
    ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "__THRESH__";
    ctx.font = "10px -apple-system, system-ui, sans-serif";
    ctx.textBaseline = "bottom";
    ctx.fillText(D.threshold.toFixed(0) + " km/h", 4, yOf(D.threshold) - 2);

    // one speed trace per athlete, thinned to the pixel grid
    A.forEach(function (a) {
      ctx.strokeStyle = a.colour; ctx.globalAlpha = A.length > 1 ? 0.75 : 0.95;
      ctx.lineWidth = 1.25; ctx.beginPath();
      const step = Math.max(1, Math.floor(a.v.length / Math.max(1, w)));
      let pen = false;
      for (let i = 0; i < a.v.length; i += step) {
        if (a.v[i] === null) { pen = false; continue; }
        const x = xOf(a.t0 - D.originT + i * a.dt);
        const y = yOf(a.v[i] / 10);
        if (!pen) { ctx.moveTo(x, y); pen = true; } else { ctx.lineTo(x, y); }
      }
      ctx.stroke(); ctx.globalAlpha = 1;
    });

    // spike ticks along the foot
    D.spikes.forEach(function (sp) {
      ctx.fillStyle = sp.kind === "artifact" ? "__ARTIFACT__" : "__EFFORT__";
      ctx.fillRect(xOf(sp.t) - 1, h - 13, 2, 11);
    });

    // playhead
    const px = xOf(t);
    ctx.strokeStyle = "__PLAYHEAD__"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
    ctx.fillStyle = "__PLAYHEAD__";
    ctx.beginPath(); ctx.arc(px, 4, 3.5, 0, Math.PI * 2); ctx.fill();
  }

  function seekFromEvent(ev) {
    const r = cv.getBoundingClientRect();
    const x = Math.min(Math.max(ev.clientX - r.left, 0), r.width);
    seek((x / r.width) * DUR);
  }
  let dragging = false;
  cv.addEventListener("pointerdown", function (e) {
    dragging = true; cv.setPointerCapture(e.pointerId); seekFromEvent(e);
  });
  cv.addEventListener("pointermove", function (e) { if (dragging) seekFromEvent(e); });
  cv.addEventListener("pointerup", function (e) {
    dragging = false; cv.releasePointerCapture(e.pointerId);
  });

  // ---- controls ---------------------------------------------------------
  const playBtn = document.getElementById("play");
  const scrub = document.getElementById("scrub");

  function seek(sec) {
    t = Math.min(Math.max(sec, 0), DUR);
    render(true);
  }
  function setPlaying(on) {
    playing = on;
    playBtn.textContent = on ? "❚❚ Pause" : "▶ Play";
    if (on) { lastFrame = null; requestAnimationFrame(tick); }
  }
  function tick(now) {
    if (!playing) return;
    if (lastFrame === null) lastFrame = now;
    t += ((now - lastFrame) / 1000) * rate;
    lastFrame = now;
    if (t >= DUR) { t = DUR; setPlaying(false); render(true); return; }
    render(false);
    requestAnimationFrame(tick);
  }

  playBtn.addEventListener("click", function () {
    if (!playing && t >= DUR) t = 0;
    setPlaying(!playing);
  });
  scrub.addEventListener("input", function () {
    seek((Number(scrub.value) / 1000) * DUR);
  });
  document.getElementById("rate").addEventListener("change", function (e) {
    rate = Number(e.target.value); lastFrame = null;
  });
  document.getElementById("follow").addEventListener("change", function (e) {
    follow = e.target.checked; if (follow) render(true);
  });
  const trailInput = document.getElementById("trail");
  trailInput.addEventListener("input", function (e) {
    trailSec = Number(e.target.value);
    document.getElementById("trailv").textContent = trailSec + "s";
    render(false);
  });

  // Seek two seconds before the spike so the approach is visible, not just
  // the instant itself.
  const LEAD = 2;
  document.getElementById("next").addEventListener("click", function () {
    const nxt = D.spikes.find(function (s) { return s.t - LEAD > t + 0.05; });
    if (nxt) seek(nxt.t - LEAD);
  });
  document.getElementById("prev").addEventListener("click", function () {
    let prev = null;
    D.spikes.forEach(function (s) { if (s.t - LEAD < t - 0.05) prev = s; });
    if (prev) seek(prev.t - LEAD);
  });

  window.addEventListener("keydown", function (e) {
    if (e.code === "Space") { e.preventDefault(); playBtn.click(); }
    else if (e.code === "ArrowRight") { e.preventDefault(); seek(t + 1); }
    else if (e.code === "ArrowLeft") { e.preventDefault(); seek(t - 1); }
  });

  window.addEventListener("resize", sizeCanvas);
  sizeCanvas();
  render(true);
})();
</script>
"""


def build_replay_html(payload: dict, theme: dict, map_height: int = 460) -> str:
    """Render the standalone player document for st.components.v1.html."""
    dark = theme.get("dark", False)
    subs = {
        "__PAYLOAD__": json.dumps(payload, separators=(",", ":")),
        "__CSS__": MAPLIBRE_CSS,
        "__JS__": MAPLIBRE_JS,
        "__MAPH__": str(int(map_height)),
        "__SCHEME__": "dark" if dark else "light",
        "__INK__": theme["ink"],
        "__SURFACE2__": theme["surface2"],
        "__BORDER__": theme["border"],
        "__ACCENT__": theme["accent"],
        "__THRESH__": theme["threshold"],
        "__EFFORT__": theme["effort"],
        "__ARTIFACT__": theme["artifact"],
        "__PLAYHEAD__": theme["playhead"],
    }
    html = _TEMPLATE
    for key, value in subs.items():
        html = html.replace(key, value)
    return html
