"""
Thin client for the Catapult OpenField Cloud (Connect) v6 API.

Endpoints used
--------------
GET /api/v6/activities
GET /api/v6/activities/{activity_id}/athletes
GET /api/v6/activities/{activity_id}/athletes/{athlete_id}/sensor   <- 10 Hz stream

Auth: Bearer token in the Authorization header.

The 10 Hz sensor payload is a list with one record per athlete/stream:
    {
      "athlete_id": "...", "device_id": 12345, "player_id": "...",
      "athlete_first_name": "...", "athlete_last_name": "...", "jersey": 7,
      "team_id": "...", "team_name": "...", "activity_id": "...",
      "stream_type": "gps" | "lps",
      "data": [ {ts, cs, lat, long, x, y, v, a, o, hr, pl, sl, mp, alt, pq,
                 ref, hdop, rv}, ... ]
    }
Units: v / rv in m/s, a in m/s^2, o in m, x/y in m, ts unix seconds,
cs = hundredths-of-a-second offset within that second (0, 10, 20 ... 90).
"""

from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, Executor, wait
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------

REGIONS: Dict[str, str] = {
    "Australia (connect-au)": "https://connect-au.catapultsports.com/api/v6",
    "Europe (connect-eu)": "https://connect-eu.catapultsports.com/api/v6",
    "United States (connect-us)": "https://connect-us.catapultsports.com/api/v6",
    "Global (connect)": "https://connect.catapultsports.com/api/v6",
}

# Candidate column names in the 10 Hz payload, in priority order.
VELOCITY_COLS = ["v", "velocity", "speed"]
RAW_VELOCITY_COLS = ["rv", "raw_velocity"]


class CatapultError(RuntimeError):
    """Raised for non-recoverable API problems, with a human-readable message."""


class CatapultClient:
    def __init__(
        self,
        token: str,
        base_url: str = REGIONS["Australia (connect-au)"],
        timeout: int = 180,
        max_retries: int = 3,
    ) -> None:
        if not token or not token.strip():
            raise CatapultError("No API token supplied.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {token.strip()}",
                "Accept": "application/json",
                "User-Agent": "velocity-spike-finder/1.0",
            }
        )
        retry = Retry(
            total=max_retries,
            backoff_factor=1.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET"]),
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_maxsize=16)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    # -- plumbing ----------------------------------------------------------

    def _get(self, path: str, params: Optional[dict] = None) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            resp = self.session.get(url, params=params, timeout=self.timeout)
        except requests.exceptions.Timeout as exc:
            raise CatapultError(
                f"Timed out after {self.timeout}s calling {path}. "
                "10 Hz pulls are large - try fewer athletes or raise the timeout."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise CatapultError(f"Network error calling {path}: {exc}") from exc

        if resp.status_code == 401:
            raise CatapultError("401 Unauthorised - the token is invalid or expired.")
        if resp.status_code == 403:
            raise CatapultError(
                "403 Forbidden - the token is valid but lacks permission for "
                f"{path}. 10 Hz sensor access is a separate API scope."
            )
        if resp.status_code == 404:
            raise CatapultError(f"404 Not found: {path}")
        if resp.status_code == 429:
            raise CatapultError("429 Rate limited - lower the concurrency and retry.")
        if not resp.ok:
            raise CatapultError(f"HTTP {resp.status_code} from {path}: {resp.text[:300]}")

        try:
            return resp.json()
        except ValueError as exc:
            raise CatapultError(
                f"Response from {path} was not JSON: {resp.text[:200]}"
            ) from exc

    # -- endpoints ---------------------------------------------------------

    def activities(self) -> pd.DataFrame:
        """All activities visible to the token, newest first."""
        payload = self._get("activities")
        rows = payload if isinstance(payload, list) else payload.get("data", [])
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        for col in ("start_time", "end_time"):
            if col in df.columns:
                df[f"{col}_dt"] = pd.to_datetime(
                    pd.to_numeric(df[col], errors="coerce"), unit="s", utc=True
                )
        if "start_time" in df.columns:
            df = df.sort_values("start_time", ascending=False)
        return df.reset_index(drop=True)

    def athletes_in_activity(self, activity_id: str) -> pd.DataFrame:
        payload = self._get(f"activities/{activity_id}/athletes")
        rows = payload if isinstance(payload, list) else payload.get("data", [])
        return pd.DataFrame(rows)

    def sensor(self, activity_id: str, athlete_id: str) -> pd.DataFrame:
        """
        10 Hz sensor stream for one athlete in one activity, flattened to one
        row per sample with the athlete/device metadata carried on every row.
        """
        payload = self._get(f"activities/{activity_id}/athletes/{athlete_id}/sensor")
        records = payload if isinstance(payload, list) else [payload]
        frames: List[pd.DataFrame] = []

        for rec in records:
            if not isinstance(rec, dict):
                continue
            samples = rec.get("data") or []
            if not samples:
                continue
            frame = pd.DataFrame(samples)

            # Halve the numeric footprint. float32 carries ~7 significant
            # digits, which is plenty for velocity, acceleration, load and
            # altitude - but NOT for lat/long, where it costs about a metre
            # and is visible on a pitch-sized trace, nor for the unix
            # timestamp, where it cannot even represent the integer.
            keep_wide = {"lat", "long", "ts", "cs"}
            for col in frame.columns:
                if col in keep_wide:
                    continue
                if pd.api.types.is_float_dtype(frame[col]):
                    frame[col] = frame[col].astype("float32")

            meta = {
                "activity_id": rec.get("activity_id", activity_id),
                "athlete_id": rec.get("athlete_id", athlete_id),
                "device_id": rec.get("device_id"),
                "player_id": rec.get("player_id"),
                "stream_type": rec.get("stream_type"),
                "athlete_first_name": rec.get("athlete_first_name"),
                "athlete_last_name": rec.get("athlete_last_name"),
                "jersey": rec.get("jersey"),
                "team_name": rec.get("team_name"),
            }
            # These are one value repeated across every sample. Stored plainly
            # that is nine full-length columns per athlete; as categoricals it
            # is nine single values plus a byte of code per row.
            for key, value in meta.items():
                frame[key] = pd.Categorical([value] * len(frame))
            frames.append(frame)

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Helpers that do not need the network
# ---------------------------------------------------------------------------


def filter_activities_by_date(
    activities: pd.DataFrame,
    start_date,
    end_date,
    tz: str = "Australia/Melbourne",
) -> pd.DataFrame:
    """
    Keep activities whose local start date falls in [start_date, end_date].
    The API has no reliable date filter, so this is done client-side on the
    full activity list.
    """
    if activities.empty or "start_time_dt" not in activities.columns:
        return activities
    local = activities["start_time_dt"].dt.tz_convert(tz)
    mask = (local.dt.date >= start_date) & (local.dt.date <= end_date)
    out = activities.loc[mask].copy()
    out["local_start"] = local.loc[mask]
    return out


def pick_velocity_column(df: pd.DataFrame, prefer_raw: bool = False) -> Optional[str]:
    order = (RAW_VELOCITY_COLS + VELOCITY_COLS) if prefer_raw else (
        VELOCITY_COLS + RAW_VELOCITY_COLS
    )
    for col in order:
        if col in df.columns and pd.to_numeric(df[col], errors="coerce").notna().any():
            return col
    return None


def detect_velocity_units(series: pd.Series) -> str:
    """
    Guess whether a velocity column is m/s or km/h.

    A 10 Hz team-sport trace tops out around 10-11 m/s (36-40 km/h). A peak
    above 25 in the raw numbers is ~90 km/h if read as m/s, which no athlete
    or plausible GPS artifact sustains as a session maximum, so treat it as
    km/h. Returns "m/s" or "km/h".
    """
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return "m/s"
    peak = float(values.quantile(0.9999))
    return "km/h" if peak > 25 else "m/s"


def activity_label(row: pd.Series, tz: str = "Australia/Melbourne") -> str:
    name = row.get("name") or row.get("activity_name") or str(row.get("id"))[:8]
    stamp = row.get("start_time_dt")
    if pd.notna(stamp):
        try:
            stamp = pd.Timestamp(stamp).tz_convert(tz).strftime("%Y-%m-%d %H:%M")
            return f"{stamp}  -  {name}"
        except (TypeError, ValueError):
            pass
    return str(name)


def chunked(items: Iterable, size: int) -> Iterable[list]:
    batch: list = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def polite_sleep(seconds: float = 0.05) -> None:
    """Small gap between requests so bulk scans do not trip the rate limiter."""
    time.sleep(seconds)


def stream_completed(
    pool: Executor,
    jobs: List[dict],
    fn: Callable[[dict], Any],
) -> Iterator[Tuple[dict, Any, Optional[BaseException]]]:
    """
    Run `fn` over `jobs` on `pool`, yielding (job, result, error) as each
    finishes and **releasing each result as soon as the caller is done with
    it**.

    The obvious version of this leaks badly:

        futures = {pool.submit(fn, job): job for job in jobs}
        for future in as_completed(futures):
            ...

    `futures` holds every Future for the whole run, and a completed Future
    keeps a reference to its own result. With one 10 Hz DataFrame per athlete
    per activity — roughly 20 MB each — a squad-wide week-long scan accumulates
    gigabytes and the process is killed by the OS partway through, with no
    Python traceback to explain it.

    Popping the Future out of the pending map and dropping the local reference
    leaves the result reachable only by the caller, so each frame is collected
    as soon as that iteration ends.
    """
    pending = {pool.submit(fn, job): job for job in jobs}
    while pending:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        while done:
            future = done.pop()          # drop the set's reference
            job = pending.pop(future)    # drop the map's reference
            try:
                yield job, future.result(), None
            except BaseException as exc:  # noqa: BLE001 - reported per job
                yield job, None, exc
            finally:
                del future               # last reference; result collectable


def peak_memory_mb() -> Optional[float]:
    """
    Peak resident memory for this process, or None where unavailable.

    Uses resource.getrusage rather than psutil so it costs no dependency. On
    Linux ru_maxrss is kilobytes; on macOS it is bytes.
    """
    try:
        import resource
        import sys
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
    except Exception:  # noqa: BLE001 - Windows, restricted sandboxes
        return None
