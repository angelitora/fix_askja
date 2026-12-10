"""
drifter_tools.py
=================

Reusable, non-interactive tools for fetching and plotting ASKJA drifter
SST/GPS data.

Mapping uses cartopy. Point/track data is plotted with no network
dependency; the optional tile basemap (Icelandic Met Office basemap by
default, or Esri World Imagery satellite, or any other XYZ source) does
require a live network call, but falls back automatically to a plain
land/coastline fill if that call fails, so a network hiccup degrades
the plot instead of crashing the notebook. All map plotting is done
against a flexible lon/lat `Domain`, matching the style used for the
SWOT tools.

The companion Jupyter notebook (`drifter_tracking.ipynb`) provides the
interactive part (domain, days-ago, SST colour range, smoothing window)
and calls into this module to do the actual work. Every plotting
function also accepts `save=`/`outfile=` so the same functions can later
be called from an unattended script for automatic report generation,
without changing anything here.
"""

from io import StringIO

import numpy as np
import pandas as pd
import requests
from requests.auth import HTTPBasicAuth

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.img_tiles as cimgt

# Web Mercator projection for map axes — deliberately cimgt's native
# `.crs` (cartopy.crs.Mercator under the hood), NOT ccrs.epsg(3857).
# The two are subtly different: epsg(3857) goes through cartopy's
# generic external EPSG/PROJ database lookup (`_EPSGProjection`, a much
# less battle-tested code path with slightly different bounds), while
# tile classes' `.crs` is cartopy's own native, well-integrated
# Mercator class — exactly what the IMO/cartopy tile examples use
# (`projection=IMO_basemap.crs`). The EPSG-based version rendered
# inconsistently between environments (worked locally, produced a
# broken map on GitHub Actions' runner) — this native class is the
# more robust choice. No network call is needed to read `.crs`.
WEB_MERCATOR_CRS = cimgt.GoogleTiles().crs


# ---------------------------------------------------------------------
# Domain
# ---------------------------------------------------------------------
class Domain:
    """
    A simple, flexible lon/lat bounding box (same pattern as the SWOT
    tools' Domain), so the same functions work for any drifter/location.
    """

    def __init__(self, lon1, lon2, lat1, lat2):
        self.lon1 = float(lon1)
        self.lon2 = float(lon2)
        self.lat1 = float(lat1)
        self.lat2 = float(lat2)

    @property
    def extent(self):
        """(lonmin, lonmax, latmin, latmax) — as used by ax.set_extent."""
        return (self.lon1, self.lon2, self.lat1, self.lat2)

    @classmethod
    def from_points(cls, lons, lats, buffer_deg=0.01, lat_buffer_factor=None,
                     robust=True, iqr_k=1.5):
        """
        Build a domain tightly bounding a set of points, plus a margin.

        `buffer_deg` is applied to longitude as-is. The north/south
        margin is `buffer_deg * lat_buffer_factor` — smaller than the
        east/west margin, because a degree of longitude covers less
        ground distance than a degree of latitude away from the equator
        (by a factor of cos(latitude)). Without this, a buffer that
        looks numerically equal in degrees ends up visually much taller
        than wide at high latitude, padding north/south far more than
        east/west in real terms.

        `lat_buffer_factor=None` (default) auto-computes cos(mean
        latitude of the points). Pass a specific value (e.g. 1.0 to
        disable the correction, matching the old behaviour) to override.

        `robust=True` (default): bounds come from the non-outlier range
        of the points (Tukey's IQR fence — see `robust_range`) instead
        of the true min/max, so a single wildly-off GPS reading (a
        sensor/telemetry glitch) doesn't blow out the domain and squish
        the real trajectory into a small corner of the map. Every point
        is still plotted regardless — this only changes which bounds get
        picked for the *default view*; an outlier just ends up outside
        the visible extent instead of dominating it. Needs at least 4
        points to bother trimming; falls back to true min/max below
        that. Set robust=False to go back to the old true-min/max
        behaviour.
        """
        lons = np.asarray(lons, dtype=float)
        lats = np.asarray(lats, dtype=float)
        if lat_buffer_factor is None:
            lat_buffer_factor = np.cos(np.radians(lats.mean()))
        lat_buffer = buffer_deg * lat_buffer_factor

        if robust and len(lons) >= 4:
            lon_min, lon_max = _iqr_inlier_range(lons, k=iqr_k)
            lat_min, lat_max = _iqr_inlier_range(lats, k=iqr_k)
        else:
            lon_min, lon_max = lons.min(), lons.max()
            lat_min, lat_max = lats.min(), lats.max()

        return cls(lon_min - buffer_deg, lon_max + buffer_deg,
                    lat_min - lat_buffer, lat_max + lat_buffer)

    @classmethod
    def from_center(cls, lons, lats, buffer_deg=0.01, lat_buffer_factor=None,
                     center="median", auto_buffer=False, min_buffer_deg=0.001,
                     auto_pad_frac=0.6, iqr_k=1.5,
                     buffer_west_deg=None, buffer_east_deg=None,
                     buffer_south_deg=None, buffer_north_deg=None):
        """
        Build a domain centered on a robust central position — appropriate
        for a moored instrument that doesn't actually move, where any
        large deviation from the typical position is GPS noise/error,
        not real movement. Simpler and more robust than `from_points()`
        for this case, since centering never looks at the spread/range
        of the data at all — an outlier can't pull the center, however
        extreme it is.

        Parameters
        ----------
        center : {'median', 'mean'}
            'median' (default) is more robust than 'mean' — a single
            wild GPS reading barely shifts the median, but can still
            noticeably pull a plain average toward itself.
        buffer_deg : float
            Fixed buffer in degrees, used as-is when `auto_buffer=False`
            (the default). A generous fixed buffer will still reach far
            enough to include a stray outlier in the *view* even though
            it can't pull the *center* — if that's happening, either
            shrink buffer_deg or use auto_buffer instead.
        auto_buffer : bool
            If True, `buffer_deg` is ignored and the buffer is instead
            computed from the real cluster's own spread (Tukey IQR-
            trimmed range — same method as `from_points`' robust mode
            and `robust_range` — so the outlier can't inflate this
            either), times `auto_pad_frac`, floored at `min_buffer_deg`.
            Adapts to however tight or loose the mooring's actual GPS
            jitter is, instead of guessing a fixed constant that can end
            up too large (an outlier reaches into view despite correct
            centering) or too small (crops real, valid jitter).
        buffer_west_deg, buffer_east_deg, buffer_south_deg, buffer_north_deg : float or None
            Override the buffer independently on each side, for an
            off-center ("eccentric") view — e.g. showing more lake to
            the east than land to the west, even though the mooring
            itself sits toward the west side of the lake. The CENTER
            point doesn't move; only how far the view extends on that
            particular side does. Any left as None falls back to the
            normal symmetric buffer (buffer_deg, or the auto-computed
            one) for that side.
        """
        lons = np.asarray(lons, dtype=float)
        lats = np.asarray(lats, dtype=float)

        if center == "median":
            lon_c, lat_c = np.median(lons), np.median(lats)
        elif center == "mean":
            lon_c, lat_c = lons.mean(), lats.mean()
        else:
            raise ValueError("center must be 'median' or 'mean'")

        if lat_buffer_factor is None:
            lat_buffer_factor = np.cos(np.radians(lat_c))

        if auto_buffer:
            lon_lo, lon_hi = _iqr_inlier_range(lons, k=iqr_k)
            lat_lo, lat_hi = _iqr_inlier_range(lats, k=iqr_k)
            lon_span = (lon_hi - lon_lo) if lon_lo is not None else 0.0
            # convert the lat span into lon-buffer-equivalent units so
            # the two are comparable, using the same factor applied below
            lat_span_as_lon = ((lat_hi - lat_lo) / max(lat_buffer_factor, 1e-9)
                                if lat_lo is not None else 0.0)
            buffer_deg = max(lon_span, lat_span_as_lon) * auto_pad_frac
            buffer_deg = max(buffer_deg, min_buffer_deg)

        lat_buffer = buffer_deg * lat_buffer_factor

        west = buffer_west_deg if buffer_west_deg is not None else buffer_deg
        east = buffer_east_deg if buffer_east_deg is not None else buffer_deg
        south = buffer_south_deg if buffer_south_deg is not None else lat_buffer
        north = buffer_north_deg if buffer_north_deg is not None else lat_buffer

        return cls(lon_c - west, lon_c + east, lat_c - south, lat_c + north)

    def __repr__(self):
        return (f"Domain(lon=[{self.lon1}, {self.lon2}], "
                f"lat=[{self.lat1}, {self.lat2}])")


# ---------------------------------------------------------------------
# 1. Fetch & prepare drifter data
# ---------------------------------------------------------------------
TIME_COL = "Timestamp(UTC)"


def fetch_drifter_raw(platform_id, days_ago, api_url, auth_user, auth_pass,
                       timeout=60):
    """
    Fetch the raw CSV text from the LDL API, exactly as the server sent it.
    Kept separate from parsing so the untouched text can be archived.
    """
    params = {"platform_id": platform_id, "days_ago": str(days_ago)}
    auth = HTTPBasicAuth(auth_user, auth_pass)
    response = requests.get(api_url, params=params, auth=auth, timeout=timeout)
    response.raise_for_status()
    return response.text


def parse_drifter_csv(text):
    """
    Parse raw API CSV text into a DataFrame indexed by UTC timestamp.
    Every column the API sends is kept (SST, GPS, voltage, whatever else),
    with whitespace stripped from the names. Returns an empty DataFrame
    with a DatetimeIndex if the text has no data rows.
    """
    if not text or not text.strip():
        return pd.DataFrame(index=pd.DatetimeIndex([], name=TIME_COL))
    df = pd.read_csv(StringIO(text))
    df.columns = df.columns.str.strip()
    if TIME_COL not in df.columns or df.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name=TIME_COL))
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    return df.set_index(TIME_COL).sort_index()


def fetch_drifter_data(platform_id, days_ago, api_url, auth_user, auth_pass,
                        smooth_window=3):
    """
    Fetch drifter SST/GPS data from the LDL API and return a DataFrame
    indexed by UTC timestamp, with an added rolling-mean SST column.
    """
    text = fetch_drifter_raw(platform_id, days_ago, api_url, auth_user, auth_pass)
    df = parse_drifter_csv(text)
    if "SST(degC)" in df.columns:
        df["sst_smooth"] = df["SST(degC)"].rolling(window=smooth_window, center=True).mean()
    return df


# ---------------------------------------------------------------------
# Archive: keep every row the drifter ever sent, in plain CSV
# ---------------------------------------------------------------------
def update_archive(new_df, archive_path):
    """
    Merge freshly fetched rows into a cumulative CSV archive and save it.

    - Rows are keyed on the timestamp; if the same timestamp arrives
      again, the newest copy wins (so a server-side correction replaces
      the old value instead of duplicating it).
    - Columns are the union of old and new, so if the API starts or stops
      sending a column nothing already archived is lost.
    - An empty fetch (sensor dead, server hiccup) never shrinks the
      archive: the existing file is left exactly as it was.

    Derived columns (e.g. 'sst_smooth') are NOT archived, only what the
    instrument actually sent.

    Returns (merged_df, n_new_rows).
    """
    import os
    new_df = new_df.drop(columns=[c for c in new_df.columns if c == "sst_smooth"],
                          errors="ignore")
    old_df = load_archive(archive_path)

    if new_df.empty:
        return old_df, 0

    n_before = len(old_df)
    merged = pd.concat([old_df, new_df])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    merged.index.name = TIME_COL
    n_new = len(merged) - n_before

    os.makedirs(os.path.dirname(archive_path) or ".", exist_ok=True)
    tmp = archive_path + ".tmp"
    merged.to_csv(tmp, date_format="%Y-%m-%d %H:%M:%S")
    os.replace(tmp, archive_path)   # atomic: a crash mid-write can't corrupt the archive
    return merged, n_new


def load_archive(archive_path):
    """Load the cumulative archive written by `update_archive` (empty if none yet)."""
    import os
    if not os.path.isfile(archive_path):
        return pd.DataFrame(index=pd.DatetimeIndex([], name=TIME_COL))
    df = pd.read_csv(archive_path)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    return df.set_index(TIME_COL).sort_index()


def save_raw_snapshot(text, raw_dir, platform_id, when=None):
    """
    Save the API response verbatim, one file per UTC day (later runs on
    the same day overwrite it). A safety net next to the merged archive:
    if parsing ever goes wrong, the original text is still there.
    ~30 KB/day, so roughly 10 MB a year.
    """
    import os
    from datetime import datetime, timezone
    when = when or datetime.now(timezone.utc)
    os.makedirs(raw_dir, exist_ok=True)
    path = os.path.join(raw_dir, f"{platform_id}_{when:%Y-%m-%d}.csv")
    with open(path, "w") as f:
        f.write(text)
    return path


# ---------------------------------------------------------------------
# Voltage / engineering channels
# ---------------------------------------------------------------------
def find_voltage_column(df):
    """
    Guess which column holds the battery/supply voltage, since the exact
    name depends on the API. Matches e.g. 'Battery(V)', 'Voltage(V)',
    'Vbatt', 'BattVolt(V)'. Returns the column name or None.
    """
    import re
    pats = [r"batt", r"volt", r"\(v\)$", r"^v[_ -]?bat", r"^vbat"]
    for pat in pats:
        for c in df.columns:
            if re.search(pat, c.strip().lower()):
                if pd.api.types.is_numeric_dtype(df[c]):
                    return c
    return None


def voltage_trend(df, col, last_days=7):
    """
    Linear trend of voltage over the last `last_days` of data, in V/day.
    Returns (slope_v_per_day, n_points) or (None, n) if too few points.
    """
    s = df[col].dropna()
    if s.empty:
        return None, 0
    s = s[s.index >= s.index.max() - pd.Timedelta(days=last_days)]
    if len(s) < 3:
        return None, len(s)
    t_days = (s.index - s.index[0]).total_seconds() / 86400.0
    if t_days.max() == 0:
        return None, len(s)
    slope = np.polyfit(np.asarray(t_days), s.values, 1)[0]
    return float(slope), len(s)


def plot_voltage(df, col, smooth_window=5, cutoff=None, trend_days=7,
                 title="Drifter supply voltage",
                 save=False, outfile="voltage.png", dpi=200, show=True):
    """
    Voltage time series over the whole archive: raw points, a rolling
    mean, an optional low-voltage cutoff line, and the recent linear trend
    drawn over the last `trend_days`.
    """
    s = df[col].dropna()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(s.index, s.values, marker="o", ms=2.5, lw=0.6, alpha=0.45,
            color="tab:blue", label="raw")
    ax.plot(s.index, s.rolling(smooth_window, center=True).mean(), lw=1.8,
            color="tab:orange", label=f"{smooth_window}-pt smoothed")

    slope, _ = voltage_trend(df, col, last_days=trend_days)
    if slope is not None:
        recent = s[s.index >= s.index.max() - pd.Timedelta(days=trend_days)]
        t = (recent.index - recent.index[0]).total_seconds() / 86400.0
        intercept = np.polyfit(np.asarray(t), recent.values, 1)[1]
        ax.plot(recent.index, intercept + slope * np.asarray(t), "k--", lw=1.2,
                label=f"last {trend_days:g} d trend: {slope*1000:+.1f} mV/day")

    if cutoff is not None:
        ax.axhline(cutoff, color="tab:red", lw=1, ls=":",
                   label=f"cutoff {cutoff:g} V")

    ax.set_ylabel(f"{col}")
    ax.set_title(title)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=8)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%y"))
    ax.set_xlabel("Time (UTC)")

    if save:
        fig.savefig(outfile, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"Saved {outfile}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_report_gaps(df, expected_interval_hours=3,
                     title="Time between reports",
                     save=False, outfile="report_gaps.png", dpi=200, show=True):
    """
    Hours between consecutive reports. A healthy drifter sits on the
    expected cadence; longer gaps (or a growing number of them) are an
    early sign of failing power or telemetry.
    """
    idx = df.index.sort_values()
    gaps = pd.Series(np.diff(idx.values).astype("timedelta64[s]").astype(float) / 3600.0,
                     index=idx[1:])
    fig, ax = plt.subplots(figsize=(12, 3.5))
    late = gaps > expected_interval_hours * 1.5
    ax.bar(gaps.index, gaps.values, width=0.08, color=np.where(late, "tab:red", "tab:gray"))
    ax.axhline(expected_interval_hours, color="k", lw=0.8, ls="--",
               label=f"expected {expected_interval_hours:g} h")
    ax.set_ylabel("Hours since previous report")
    ax.set_title(title)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%y"))
    if save:
        fig.savefig(outfile, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"Saved {outfile}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_all_channels(df, exclude=(), title="All numeric channels",
                      save=False, outfile="channels.png", dpi=150, show=True):
    """
    One small panel per numeric column in the archive — a catch-all so
    any engineering channel the API sends (voltage, tilt, drogue, SNR,
    ...) gets a plot without code changes.
    """
    cols = [c for c in df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
            and df[c].notna().any()]
    if not cols:
        return None
    fig, axes = plt.subplots(len(cols), 1, figsize=(12, 2.0 * len(cols) + 0.6),
                              sharex=True, squeeze=False)
    for ax, c in zip(axes[:, 0], cols):
        s = df[c].dropna()
        ax.plot(s.index, s.values, marker="o", ms=1.8, lw=0.5, color="tab:blue")
        ax.set_ylabel(c, fontsize=8, rotation=0, ha="right", va="center")
        ax.grid(True)
        lo, hi = robust_range(s.values)
        if lo is not None and lo < hi:
            ax.set_ylim(lo, hi)
    axes[0, 0].set_title(title)
    axes[-1, 0].xaxis.set_major_locator(mdates.AutoDateLocator())
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%y"))
    fig.tight_layout()
    if save:
        fig.savefig(outfile, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"Saved {outfile}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def summarize_latest_temperature(df, window_hours=3, expected_interval_hours=3,
                                  stale_multiplier=2):
    """
    Summarize the most recent temperature readings: the average SST over
    the last `window_hours`, and how stale that data actually is.

    The drifter normally reports every `expected_interval_hours` (3h by
    default), but can miss reports — most commonly when it's far enough
    north that satellite coverage gets patchy. Rather than silently
    showing a 3h average built from a single very-old point (or no
    points), this flags when the latest report is older than expected,
    so a report/dashboard can say "no update in the last few hours"
    instead of implying the ocean is currently that temperature.

    Parameters
    ----------
    df : DataFrame
        Output of `fetch_drifter_data` (needs a DatetimeIndex and an
        'SST(degC)' column).
    window_hours : float
        Averaging window, measured back from the most recent report
        (not from "now") — e.g. 3 means "the last 3 hours of data the
        drifter actually sent".
    expected_interval_hours : float
        Normal reporting cadence, used only to decide what counts as
        "stale" relative to real time.
    stale_multiplier : float
        Data is flagged stale if the gap since the last report exceeds
        `expected_interval_hours * stale_multiplier`.

    Returns
    -------
    dict with keys:
        'latest_time'      : timestamp of the most recent report
        'age_hours'        : hours between now and that report
        'is_stale'         : bool, True if age exceeds the stale threshold
        'window_mean'      : mean SST over the last `window_hours` of
                              *reported* data (None if no data in window)
        'window_n'         : number of readings averaged
        'text'             : a ready-to-display one/two-line summary
    """
    if df.empty:
        return {
            "latest_time": None, "age_hours": None, "is_stale": True,
            "window_mean": None, "window_n": 0,
            "text": "No drifter data available.",
        }

    latest_time = df.index.max()
    now = pd.Timestamp.now(tz=latest_time.tz) if latest_time.tzinfo else pd.Timestamp.now()
    age_hours = (now - latest_time).total_seconds() / 3600.0
    is_stale = age_hours > expected_interval_hours * stale_multiplier

    window_df = df[df.index >= latest_time - pd.Timedelta(hours=window_hours)]
    window_mean = window_df["SST(degC)"].mean() if len(window_df) else None
    window_n = len(window_df)

    if window_mean is None:
        text = "No temperature readings available in the requested window."
    else:
        text = (f"Average SST over the last {window_hours:g}h of reported "
                f"data: {window_mean:.2f}\u00b0C ({window_n} reading"
                f"{'s' if window_n != 1 else ''}, ending {latest_time:%Y-%m-%d %H:%M} UTC).")

    if is_stale:
        text += (f" Note: last report was {age_hours:.1f}h ago — longer than "
                 f"the usual ~{expected_interval_hours:g}h cadence, likely a "
                 f"gap in satellite coverage (e.g. drifter too far north). "
                 f"This average may not reflect current conditions.")

    return {
        "latest_time": latest_time,
        "age_hours": age_hours,
        "is_stale": is_stale,
        "window_mean": window_mean,
        "window_n": window_n,
        "text": text,
    }


# ---------------------------------------------------------------------
# Shared "very high temperature" detection — same definition used by
# plot_timeseries's dark-red highlight AND plot_map's extreme-location
# markers, so both always agree on what counts as extreme.
# ---------------------------------------------------------------------
def compute_extreme_flags(df, smooth_window=3, extreme_smooth_window=5,
                           extreme_threshold_std=1.0, exclude_first_days=1):
    """
    Identify which rows of `df` have "very high" SST.

    Parameters mean the same as in `plot_timeseries` — see there for the
    full explanation of the smoothing/baseline/threshold logic.

    Returns
    -------
    dict with keys:
        'is_extreme'     : bool Series aligned to df.index
        'sst_smooth'     : Series, main-window smoothed SST
        'extreme_smooth' : Series, extreme-window smoothed SST
        'baseline'       : float, baseline mean SST used
        'extreme_std'    : float, std of the baseline-period anomaly
    """
    sst_smooth = df["SST(degC)"].rolling(window=smooth_window, center=True).mean()

    baseline_start = df.index.min() + pd.Timedelta(days=exclude_first_days)
    baseline_mask = df.index >= baseline_start
    if not baseline_mask.any():
        baseline_mask = np.ones(len(df), dtype=bool)  # exclusion window ate the whole record
    baseline = df.loc[baseline_mask, "SST(degC)"].mean()

    baseline_anomaly = sst_smooth[baseline_mask] - baseline
    extreme_std = baseline_anomaly.std()

    extreme_smooth = df["SST(degC)"].rolling(window=extreme_smooth_window, center=True).mean()
    extreme_anomaly = extreme_smooth - baseline
    is_extreme = extreme_anomaly > extreme_threshold_std * extreme_std

    return {
        "is_extreme": is_extreme,
        "sst_smooth": sst_smooth,
        "extreme_smooth": extreme_smooth,
        "baseline": baseline,
        "extreme_std": extreme_std,
    }


# ---------------------------------------------------------------------
# 2. Time series plot: raw+smoothed SST, plus an anomaly panel
# ---------------------------------------------------------------------
def _iqr_inlier_range(values, k=1.5):
    """
    Min/max of `values` after excluding points outside Tukey's IQR
    fence (values farther than k * IQR from the 25th/75th percentile).
    Unlike a fixed percentile cutoff, this correctly excludes a true
    outlier regardless of how many points there are — e.g. 1 bad point
    out of 60 (~1.7%) would still partly influence a 1st/99th percentile
    cutoff, since 1.7% straddles that threshold, but the IQR fence
    identifies it as an outlier and drops it entirely, since Q1/Q3
    themselves aren't affected by a single extreme point.

    Returns (None, None) if there's no valid (finite) data.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None, None
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return values.min(), values.max()
    lo_fence, hi_fence = q1 - k * iqr, q3 + k * iqr
    inliers = values[(values >= lo_fence) & (values <= hi_fence)]
    if len(inliers) == 0:
        inliers = values  # everything got fenced out somehow — don't crash
    return inliers.min(), inliers.max()


def robust_range(values, k=1.5, pad_frac=0.1):
    """
    Padded (lo, hi) range spanning the non-outlier points in `values`
    (via `_iqr_inlier_range`), instead of plain min/max — so a single
    wild outlier (a sensor glitch, a telemetry error) doesn't single-
    handedly stretch an axis and squish all the real data into an
    unreadable sliver. The outlier itself is still drawn on the plot, it
    just ends up clipped outside the visible range rather than
    dictating it.

    Returns (None, None) if there's no valid (finite) data.
    """
    lo, hi = _iqr_inlier_range(values, k=k)
    if lo is None:
        return None, None
    span = hi - lo
    pad = span * pad_frac if span > 0 else max(abs(hi), 1.0) * pad_frac
    return lo - pad, hi + pad


def plot_timeseries(df, smooth_window=3, extreme_smooth_window=5,
                     extreme_threshold_std=1.0, exclude_first_days=1,
                     title="Drifter surface temperature",
                     robust_ylim=True, ylim_iqr_k=1.5, ylim=None,
                     save=False, outfile="timeseries.png", dpi=300):
    """
    Two-panel time series plot:
      - top: raw + smoothed SST (as before).
      - bottom: anomaly relative to the record's own mean, ENSO/ONI
        style — red where above average, blue where below — with a
        darker red band for sustained very-high-temperature periods.

    The "very high" highlight is computed on a heavier smooth
    (`extreme_smooth_window`, default 5 points) than the main line
    (`smooth_window`, default 3), so a single noisy spike doesn't get
    flagged — only stretches that stay elevated hold up under the
    heavier smoothing. Same definition as `compute_extreme_flags`, which
    `plot_map` also uses so the anomaly panel and the maps agree.

    Date-axis ticks use matplotlib's adaptive locator/formatter, so
    spacing and label format adjust automatically whether the record
    spans days or months, instead of a fixed interval that gets crowded
    or too sparse depending on how much data you actually have.

    Parameters
    ----------
    df : DataFrame
        Needs an 'SST(degC)' column and a DatetimeIndex. `sst_smooth` is
        (re)computed here from `smooth_window`, so the column doesn't
        need to already exist (and isn't mutated in place on `df`).
    smooth_window : int
        Rolling-mean window for the main smoothed line/anomaly fill.
    extreme_smooth_window : int
        Rolling-mean window used only to decide which periods count as
        "very high" — independent of, and normally larger than,
        `smooth_window`.
    extreme_threshold_std : float
        A period is flagged "very high" when its extreme-smoothed
        anomaly exceeds this many standard deviations (of the main
        anomaly series) above zero.
    exclude_first_days : float
        Days at the start of the record excluded from the baseline mean
        and standard deviation (but still shown on the plot) — the first
        day is typically deployment/handling, not representative of the
        water the drifter settles into. Set to 0 to use the whole
        record for the baseline.
    robust_ylim : bool
        If True (default) and `ylim` isn't given, the top panel's y-axis
        is set from the non-outlier range of the raw SST data (via
        `robust_range`, using Tukey's IQR fence) instead of matplotlib's
        default autoscale (true min/max) — so one bad reading doesn't
        stretch the axis. Set False to go back to plain autoscale.
    ylim : (float, float) or None
        If given, this FIXED range is used for the top panel's y-axis
        directly — no data-dependent logic at all (ignores robust_ylim
        entirely), so it never crops real data as long as the range you
        pick is wide enough. Pass e.g. (SST_VMIN, SST_VMAX) to match the
        same fixed range used for the maps' color scale.
    """
    flags = compute_extreme_flags(
        df, smooth_window=smooth_window,
        extreme_smooth_window=extreme_smooth_window,
        extreme_threshold_std=extreme_threshold_std,
        exclude_first_days=exclude_first_days,
    )
    df = df.copy()
    df["sst_smooth"] = flags["sst_smooth"]
    baseline = flags["baseline"]
    is_extreme = flags["is_extreme"]
    anomaly = df["sst_smooth"] - baseline

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 9), sharex=True,
        gridspec_kw={"height_ratios": [1, 1.3], "hspace": 0.08},
    )

    # --- panel 1: raw + smoothed SST ---
    ax1.plot(df.index, df["SST(degC)"], marker="o", ms=3, lw=0.8,
            alpha=0.4, color="tab:blue", label="raw SST")
    ax1.plot(df.index, df["sst_smooth"], marker="o", ms=4, lw=1.5,
            color="tab:red", label=f"{smooth_window}-pt smoothed")
    if ylim is not None:
        ax1.set_ylim(*ylim)
    elif robust_ylim:
        ylo, yhi = robust_range(df["SST(degC)"].values, k=ylim_iqr_k)
        if ylo is not None:
            ax1.set_ylim(ylo, yhi)
    ax1.set_ylabel("SST (\u00b0C)")
    ax1.set_title(title)
    ax1.grid(True)
    ax1.legend()

    # --- panel 2: anomaly, El Ni\u00f1o/La Ni\u00f1a style ---
    ax2.axhline(0, color="k", lw=0.8)
    ax2.fill_between(df.index, anomaly, 0, where=(anomaly >= 0),
                      color="tab:red", alpha=0.5, interpolate=True,
                      label="above average")
    ax2.fill_between(df.index, anomaly, 0, where=(anomaly < 0),
                      color="tab:blue", alpha=0.5, interpolate=True,
                      label="below average")
    ax2.fill_between(df.index, anomaly, 0, where=is_extreme,
                      color="#67000d", alpha=0.95, interpolate=True,
                      label=f"very high (>{extreme_threshold_std:g}\u03c3, "
                            f"{extreme_smooth_window}-pt smooth)")
    # No y-limit cropping here (unlike panel 1) — this panel exists
    # specifically to show real extremes, so it always uses full
    # autoscale rather than any outlier-trimmed range.
    ax2.set_ylabel("Anomaly (\u00b0C)")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8)

    # --- flexible tick spacing, dd.mm date labels ---
    locator = mdates.AutoDateLocator()
    formatter = mdates.DateFormatter("%d.%m")
    ax2.xaxis.set_major_locator(locator)
    ax2.xaxis.set_major_formatter(formatter)
    ax2.set_xlabel("Time (UTC)")
    fig.autofmt_xdate(rotation=0)

    if save:
        fig.savefig(outfile, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"Saved {outfile}")

    plt.show()
    return fig


# ---------------------------------------------------------------------
# 3. Bathymetry contours, loaded from a precomputed CSV
# ---------------------------------------------------------------------
def load_contours(path):
    """
    Load bathymetry contour lines from a CSV with columns:
    contour_id, level, lon, lat. Returns a list of dicts:
    {'level': ..., 'lon': array, 'lat': array} — one per contour_id.

    (This replaces the old geopandas/shapely-based `load_contours`, since
    cartopy just needs plain lon/lat arrays to draw lines — no projected
    GeoDataFrame required.)
    """
    df_c = pd.read_csv(path)
    contours = []
    for cid, group in df_c.groupby("contour_id"):
        contours.append({
            "level": group["level"].iloc[0],
            "lon": group["lon"].values,
            "lat": group["lat"].values,
        })
    return contours


def add_contours(ax, contours, color="k", linewidth=0.4):
    """Draw contour lines (from `load_contours`) on a cartopy GeoAxes."""
    if not contours:
        return
    for c in contours:
        ax.plot(c["lon"], c["lat"], color=color, linewidth=linewidth,
                transform=ccrs.PlateCarree(), zorder=4)


# ---------------------------------------------------------------------
# Tile basemaps (any XYZ source, with graceful fallback)
# ---------------------------------------------------------------------
# Named sources — add more here as you find useful ones. Any XYZ URL
# template with {x}/{y}/{z} placeholders works; cartopy's GoogleTiles
# just formats the string, so the placeholder order doesn't matter.
TILE_SOURCES = {
    "satellite": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Imagery/MapServer/tile/{z}/{y}/{x}"
    ),
    "imo": (
        "https://geo.vedur.is/geoserver/www/"
        "imo_basemap_epsg3857/{z}/{x}/{y}.png"
    ),
}


def _auto_zoom_level(domain, min_zoom=3, max_zoom=17):
    """Pick a tile zoom level that roughly matches the domain's extent."""
    lon_span = max(domain.lon2 - domain.lon1, 1e-9)
    for z in range(max_zoom, min_zoom, -1):
        tile_deg = 360 / (2 ** z)
        if tile_deg >= lon_span:
            return z
    return min_zoom


def _tile_url_reachable(url_template, timeout=3):
    """
    Quick reachability probe for a tile URL template, using a single
    low-zoom sample tile (z=1, x=0, y=0). ax.add_image() from cartopy
    swallows per-tile HTTP errors internally (logs them, doesn't raise),
    so a try/except around it never actually detects failure — it would
    otherwise silently render a blank background. Checking reachability
    up front lets us fall back cleanly instead.
    """
    try:
        sample_url = url_template.format(x=0, y=0, z=1)
        r = requests.get(sample_url, timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def add_tile_basemap(ax, domain, source="satellite", zoom=None,
                      fallback_color="0.85"):
    """
    Add a tile-based basemap to a cartopy GeoAxes, from any named source
    in `TILE_SOURCES` (or a raw XYZ URL template string). Falls back to
    a plain land fill (no network needed) if the tile server isn't
    reachable, so a network hiccup degrades the plot instead of
    silently rendering a blank background.

    Parameters
    ----------
    ax : GeoAxes
    domain : Domain
        Used to auto-pick a sensible zoom level if `zoom` isn't given.
    source : str
        A key in `TILE_SOURCES` (e.g. 'satellite', 'imo'), or a raw XYZ
        URL template string with {x}/{y}/{z} placeholders.
    zoom : int or None
        Tile zoom level (higher = more detail, slower). None = auto.
    fallback_color : str
        Land fill colour used only if the tile server is unreachable.

    Returns
    -------
    bool
        True if the tile imagery was added, False if it fell back.
    """
    url_template = TILE_SOURCES.get(source, source)

    if zoom is None:
        zoom = _auto_zoom_level(domain)

    if _tile_url_reachable(url_template):
        try:
            tiler = cimgt.GoogleTiles(url=url_template)
            ax.add_image(tiler, zoom)
            return True
        except Exception as e:
            print(f"Basemap '{source}' failed while rendering ({e}); "
                  f"falling back to a plain land fill.")
    else:
        print(f"Basemap '{source}' tile server unreachable; "
              f"falling back to a plain land fill.")

    ax.add_feature(cfeature.LAND, facecolor=fallback_color)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    return False


# ---------------------------------------------------------------------
# Diagnostic map, built up incrementally from the proven-working baseline
# (basemap + plain points) by toggling individual features on. Use this
# to isolate exactly which layer breaks rendering, one at a time, rather
# than guessing — turn on ONE of show_gridlabels/show_colorbar/contours/
# show_extreme at a time and compare.
# ---------------------------------------------------------------------
def plot_map_simple(df, domain, basemap="imo", zoom=None,
                     title="Drifter track", point_color="red",
                     n_last=None,
                     color_by_sst=False, vmin=4.5, vmax=6.5, cmap="plasma",
                     alpha=0.7,
                     show_colorbar=False,
                     contours=None,
                     show_extreme=False, smooth_window=5,
                     extreme_smooth_window=10, extreme_threshold_std=5.0,
                     exclude_first_days=1, extreme_color="black",
                     extreme_marker="o", extreme_size=80, extreme_alpha=0.7,
                     show_gridlabels=False,
                     show_trajectory=False, show_recent_marker=False,
                     point_size=30, recent_marker_size_factor=2.0,
                     recent_marker_edgewidth=2.0,
                     figsize=(9, 8), save=False, outfile="map_simple.png",
                     dpi=300):
    """
    Map built from individually-verified pieces, each toggled on
    explicitly. Originally a diagnostic tool (hence the name) for
    isolating a rendering bug in the fancier `plot_map` — every feature
    here was confirmed working in isolation and in combination, so this
    is now the primary/recommended map function; `plot_map` is kept in
    this file but unused, in favor of this more robustly-tested path.

    n_last          : if set, only the last n_last rows are plotted
                       (e.g. "most recent positions" map). Extreme flags
                       are still computed on the FULL df first, so the
                       baseline/threshold stay consistent with the other
                       maps — only which points are drawn changes.
    show_gridlabels : add draw_labels=True gridlines (vs. plain unlabeled
                       gridlines in the baseline)
    color_by_sst + show_colorbar : color points by SST and add the
                       colorbar (plain ax= colorbar — see comment at the
                       call site for why not a pixel-matched one)
    contours        : pass a `load_contours()` result to draw them
    show_extreme    : mark "very high" SST locations
    show_trajectory : draw the connecting track line + legend
    show_recent_marker : draw the open-circle "most recent position"
                       marker
    alpha, extreme_alpha : transparency of the main points / extreme
                       markers respectively.
    point_size : area (matplotlib scatter `s=`) of the main data points.
    recent_marker_size_factor : size of the "most recent position" open
                       circle, as a multiple of the main points'
                       diameter — default 2.0 means twice as wide.
    recent_marker_edgewidth : line thickness of that open circle.
    """
    full_df = df
    sub = df.iloc[-n_last:] if n_last else df

    fig = plt.figure(figsize=figsize)
    ax = plt.axes(projection=WEB_MERCATOR_CRS)
    ax.set_extent(domain.extent, crs=ccrs.PlateCarree())

    if basemap == "land":
        ax.add_feature(cfeature.LAND, facecolor="0.85")
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    elif basemap:
        add_tile_basemap(ax, domain, source=basemap, zoom=zoom)

    lon = sub["GPS-Longitude(deg)"].values
    lat = sub["GPS-Latitude(deg)"].values

    if show_trajectory:
        ax.plot(lon, lat, color="gray", linewidth=0.5, zorder=2,
                label="drifter track", transform=ccrs.PlateCarree())

    if color_by_sst:
        sst = sub["sst_smooth"].values
        sc = ax.scatter(lon, lat, c=sst, cmap=cmap, vmin=vmin, vmax=vmax,
                         s=point_size, alpha=alpha, zorder=3, transform=ccrs.PlateCarree())
    else:
        sc = ax.scatter(lon, lat, color=point_color, s=point_size, alpha=alpha,
                         zorder=3, transform=ccrs.PlateCarree())

    add_contours(ax, contours)

    if show_extreme:
        flags = compute_extreme_flags(
            full_df, smooth_window=smooth_window,
            extreme_smooth_window=extreme_smooth_window,
            extreme_threshold_std=extreme_threshold_std,
            exclude_first_days=exclude_first_days,
        )
        is_extreme_sub = flags["is_extreme"].loc[sub.index].values
        if is_extreme_sub.any():
            ax.scatter(lon[is_extreme_sub], lat[is_extreme_sub], marker=extreme_marker,
                       s=extreme_size, color=extreme_color, alpha=extreme_alpha,
                       zorder=6, transform=ccrs.PlateCarree())

    if show_recent_marker:
        # markersize (ax.plot) is a diameter in points, but point_size
        # (ax.scatter's s=) is an area in points^2 -- convert so the
        # comparison is actually "N times as wide", not mismatched units.
        point_diameter = 2 * np.sqrt(point_size / np.pi)
        recent_marker_size = point_diameter * recent_marker_size_factor
        ax.plot(lon[-1], lat[-1], marker="o", markersize=recent_marker_size,
                markerfacecolor="none", markeredgecolor="black",
                markeredgewidth=recent_marker_edgewidth, zorder=7,
                transform=ccrs.PlateCarree())

    if show_gridlabels:
        gl = ax.gridlines(draw_labels=True, linewidth=0.5)
        gl.top_labels = False
        gl.right_labels = False
    else:
        ax.gridlines(linewidth=0.5)

    if show_colorbar and color_by_sst:
        # Plain ax= colorbar: matplotlib's own standard, extensively
        # tested mechanism (used in virtually every cartopy tutorial).
        # It won't match the map's height pixel-for-pixel (the original,
        # purely cosmetic complaint), but unlike the two manually-sized
        # approaches tried before this, it doesn't depend on capturing
        # the axes' position at one moment and hoping it doesn't shift —
        # which is exactly what broke once combined with several other
        # artists (title, legend, gridlabels, markers) all at once.
        fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.05, label="Temperature (\u00b0C)")

    ax.set_title(title)
    if show_trajectory:
        ax.legend(loc="lower left", fontsize=8)

    if save:
        fig.savefig(outfile, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"Saved {outfile}")

    plt.show()
    return fig


# ---------------------------------------------------------------------
# 4. Maps
# ---------------------------------------------------------------------
def plot_map(df, domain, contours=None, title="Drifter track",
             n_last=None, show_trajectory=True,
             vmin=4.5, vmax=6.5, cmap="plasma",
             basemap="imo", zoom=None, land_color="0.85",
             show_extreme=True, extreme_color="black",
             extreme_marker="o", extreme_size=80,
             smooth_window=5, extreme_smooth_window=10,
             extreme_threshold_std=5.0, exclude_first_days=1,
             figsize=(9, 8),
             save=False, outfile="map.png", dpi=300):
    """
    Plot drifter positions coloured by (smoothed) SST on a cartopy map.

    Parameters
    ----------
    df : DataFrame
        Output of `fetch_drifter_data` — needs GPS-Longitude(deg),
        GPS-Latitude(deg), sst_smooth columns.
    domain : Domain
        Lon/lat extent to plot.
    contours : list of dict or None
        Output of `load_contours`, or None to skip.
    n_last : int or None
        If set, only the last n_last rows are plotted (e.g. "most recent
        positions" map).
    show_trajectory : bool
        Draw a thin line connecting the plotted points.
    basemap : str or None
        A key in `TILE_SOURCES` ('satellite', 'imo'), a raw XYZ URL
        template, 'land', or None.
        'satellite'/'imo'/<url> — tile imagery, with automatic fallback
                      to 'land' if the tile request fails.
        'land'      — plain cartopy land fill + coastline, no network.
        None        — no basemap layer at all (just gridlines/points).
    zoom : int or None
        Tile zoom level for a tile-based basemap. None = auto, based on
        the domain's extent.
    show_extreme : bool
        If True (default), mark locations where SST was "very high" —
        same definition as `plot_timeseries`'s dark-red highlight, via
        `compute_extreme_flags` — with a distinct marker, so spatial
        patterns in extreme readings are visible. Always computed on the
        FULL record (not just the points shown for an n_last map), so
        the baseline/threshold stay consistent across every map.
    extreme_color, extreme_marker, extreme_size :
        Style of the "very high" marker. Default: solid black 'X'.
    smooth_window, extreme_smooth_window, extreme_threshold_std,
    exclude_first_days :
        Same meaning as in `plot_timeseries` — keep these matched to
        whatever you used there so the maps and the anomaly panel agree
        on which points are flagged.
    """
    sub = df.iloc[-n_last:] if n_last else df
    lon = sub["GPS-Longitude(deg)"].values
    lat = sub["GPS-Latitude(deg)"].values
    sst = sub["sst_smooth"].values

    if show_extreme:
        flags = compute_extreme_flags(
            df, smooth_window=smooth_window,
            extreme_smooth_window=extreme_smooth_window,
            extreme_threshold_std=extreme_threshold_std,
            exclude_first_days=exclude_first_days,
        )
        # Computed on the full df; align down to just the rows in `sub`
        # (e.g. for an n_last map) via the shared DatetimeIndex.
        is_extreme_sub = flags["is_extreme"].loc[sub.index].values
    else:
        is_extreme_sub = None

    # Use Web Mercator for the axes themselves (not PlateCarree). All the
    # XYZ tile sources here (imo, satellite, or a custom URL) are Web
    # Mercator, and — more importantly — PlateCarree stretches longitude
    # and latitude by the same amount per degree, which visibly distorts
    # shapes away from the equator (at 65\u00b0N, 1\u00b0 of longitude covers
    # ~42% as much ground distance as 1\u00b0 of latitude). Web Mercator is
    # locally shape-correct, which is why the IMO/cartopy tile examples
    # use it (`projection=IMO_basemap.crs`) instead of PlateCarree.
    # NOTE: no constrained_layout here — matplotlib's layout engines
    # (constrained_layout, and axes_grid1-based colorbars we used to use
    # here) both have known rough edges with cartopy GeoAxes, especially
    # once a real raster tile image is drawn. The colorbar below is
    # positioned manually instead, and bbox_inches="tight" at save time
    # handles final spacing.
    fig = plt.figure(figsize=figsize)
    ax = plt.axes(projection=WEB_MERCATOR_CRS)
    # domain.extent is in lon/lat degrees, not Web Mercator metres, so
    # set_extent needs to be told what CRS those numbers are in.
    ax.set_extent(domain.extent, crs=ccrs.PlateCarree())

    if basemap == "land":
        ax.add_feature(cfeature.LAND, facecolor=land_color)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    elif basemap:
        add_tile_basemap(ax, domain, source=basemap, zoom=zoom,
                          fallback_color=land_color)
    # basemap=None/falsy: no background layer added

    if show_trajectory:
        ax.plot(lon, lat, color="gray", linewidth=0.5, zorder=2,
                label="drifter track", transform=ccrs.PlateCarree())

    sc = ax.scatter(lon, lat, c=sst, cmap=cmap, s=30,
                     vmin=vmin, vmax=vmax, alpha=0.7, zorder=3,
                     transform=ccrs.PlateCarree())

    add_contours(ax, contours)

    if show_extreme and is_extreme_sub is not None and is_extreme_sub.any():
        ax.scatter(lon[is_extreme_sub], lat[is_extreme_sub],
                   marker=extreme_marker, s=extreme_size,
                   color=extreme_color, alpha=0.7,
                   zorder=6, transform=ccrs.PlateCarree(),
                   label=f"very high SST (>{extreme_threshold_std:g}\u03c3)")

    # mark most recent position
    ax.plot(lon[-1], lat[-1], marker="o", markersize=14,
            markerfacecolor="none", markeredgecolor="black", zorder=5,
            transform=ccrs.PlateCarree())

    gl = ax.gridlines(draw_labels=True, linewidth=0.5)
    gl.top_labels = False
    gl.right_labels = False

    # Plain ax= colorbar — matplotlib's own standard, extensively tested
    # mechanism. Two prior attempts at pixel-perfect height matching
    # (mpl_toolkits.axes_grid1, then manually capturing ax.get_position())
    # both broke once combined with everything else this map draws at
    # once (title, legend, gridlabels, markers, contours) — confirmed via
    # a step-by-step diagnostic (plot_map_simple) that isolated it to
    # exactly that combination. This version won't match the map's height
    # pixel-for-pixel (the original, purely cosmetic complaint), but
    # doesn't depend on capturing axes position at one moment and hoping
    # it doesn't shift once more artists are added afterward.
    fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.05, label="Temperature (\u00b0C)")

    ax.set_title(title)
    has_extreme_marker = show_extreme and is_extreme_sub is not None and is_extreme_sub.any()
    if show_trajectory or has_extreme_marker:
        ax.legend(loc="lower left", fontsize=8)

    if save:
        fig.savefig(outfile, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"Saved {outfile}")

    plt.show()
    return fig


# ---------------------------------------------------------------------
# Health page: one stacked figure, panels in a chosen order
# ---------------------------------------------------------------------
def resolve_column(df, name):
    """
    Find `name` among df's columns, ignoring spaces and case — so
    'Battery (volts)' and 'Battery(volts)' both match. Returns the real
    column name, or None.
    """
    if name is None:
        return None
    key = name.replace(" ", "").lower()
    for c in df.columns:
        if c.replace(" ", "").lower() == key:
            return c
    return None


GAPS = "__report_gaps__"   # special panel key: hours between reports


def plot_health_panels(df, panels, smooth_window=5, trend_days=7,
                       expected_interval_hours=3, title=None,
                       save=False, outfile="health.png", dpi=200, show=True):
    """
    Stacked time series with a shared time axis, one panel per entry in
    `panels`, drawn top to bottom in the order given. Each entry is a dict:

        {"col": <column name or GAPS>, "label": <y-axis label>,
         "ylim": (lo, hi) or None, "trend": bool, "height": float}

    - ylim=None uses an outlier-trimmed range (robust_range), so a single
      GPS glitch doesn't flatten the panel.
    - trend=True adds a smoothed line and the linear trend over the last
      `trend_days` (meant for the voltage panel).
    - col=GAPS draws hours between consecutive reports (late ones in red).
    Panels whose column isn't in df are skipped with a printed note.
    """
    usable = []
    for p in panels:
        if p["col"] == GAPS:
            usable.append((p, GAPS))
        else:
            real = resolve_column(df, p["col"])
            if real is None or not df[real].notna().any():
                print(f"Health plot: column {p['col']!r} not found, skipping.")
            else:
                usable.append((p, real))
    if not usable:
        return None

    heights = [p.get("height", 1.0) for p, _ in usable]
    fig, axes = plt.subplots(len(usable), 1, sharex=True, squeeze=False,
                              figsize=(12, 1.9 * sum(heights) + 0.8),
                              gridspec_kw={"height_ratios": heights, "hspace": 0.12})
    axes = axes[:, 0]

    for ax, (p, col) in zip(axes, usable):
        if col == GAPS:
            idx = df.index.sort_values()
            gaps = pd.Series(np.diff(idx.values).astype("timedelta64[s]").astype(float) / 3600.0,
                             index=idx[1:])
            late = gaps.values > expected_interval_hours * 1.5
            ax.vlines(gaps.index, 0, gaps.values, lw=1.2,
                      colors=np.where(late, "tab:red", "0.55"))
            ax.axhline(expected_interval_hours, color="k", lw=0.8, ls="--",
                       label=f"expected {expected_interval_hours:g} h")
            ax.set_ylim(0, max(gaps.max() * 1.1 if len(gaps) else 0,
                               expected_interval_hours * 2))
            ax.legend(loc="upper left", fontsize=8)
        else:
            s = df[col].dropna()
            ax.plot(s.index, s.values, marker="o", ms=2, lw=0.5, alpha=0.6,
                    color="tab:blue", label="raw" if p.get("trend") else None)
            if p.get("trend"):
                ax.plot(s.index, s.rolling(smooth_window, center=True).mean(),
                        lw=1.6, color="tab:orange", label=f"{smooth_window}-pt smoothed")
                slope, _ = voltage_trend(df, col, last_days=trend_days)
                if slope is not None:
                    recent = s[s.index >= s.index.max() - pd.Timedelta(days=trend_days)]
                    t = np.asarray((recent.index - recent.index[0]).total_seconds() / 86400.0)
                    b = np.polyfit(t, recent.values, 1)[1]
                    ax.plot(recent.index, b + slope * t, "k--", lw=1.2,
                            label=f"last {trend_days:g} d: {slope*1000:+.1f} mV/day")
                ax.legend(loc="lower left", fontsize=8)
            if p.get("ylim"):
                ax.set_ylim(*p["ylim"])
            else:
                lo, hi = robust_range(s.values)
                if lo is not None and lo < hi:
                    ax.set_ylim(lo, hi)
            ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        ax.set_ylabel(p.get("label", col))
        ax.grid(True)

    if title:
        axes[0].set_title(title)
    axes[-1].xaxis.set_major_locator(mdates.AutoDateLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%y"))
    axes[-1].set_xlabel("Time (UTC)")

    if save:
        fig.savefig(outfile, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"Saved {outfile}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
