"""
generate_report.py
===================

Builds a static HTML report (docs/index.html + docs/assets/*.png) with
the latest ASKJA drifter temperature summary and plots. Meant to be run
periodically (e.g. every 3 hours) by .github/workflows/update_report.yml,
but works the same run locally:

    python generate_report.py

Uses drifter_tools.py for all the actual fetch/plot/summary logic —
nothing here duplicates that; this file is just the "build one static
page" orchestration.
"""

import os
import glob
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")   # headless: no display on GitHub Actions
import pandas as pd

import drifter_tools as dt

# ---------------------------------------------------------------
# Config
# ---------------------------------------------------------------
PLATFORM_ID = "300534068744010"
DAYS_AGO = 36
API_URL = "https://ldl.ucsd.edu/cgi-bin/projects/pbe-micro-svp/drifter.py"

# Credentials: prefer environment variables (set as GitHub Actions
# secrets — see .github/workflows/update_report.yml) so nothing
# sensitive has to live in the committed script. `or` (not
# os.environ.get(key, default)) so an empty-but-set env var still falls
# back cleanly, which matters because GitHub sets referenced-but-unset
# secrets to an empty string rather than omitting them.
AUTH_USER = os.environ.get("DRIFTER_AUTH_USER") or "pbe-gom"
AUTH_PASS = os.environ.get("DRIFTER_AUTH_PASS") or "msvp"

SMOOTH_WINDOW = 5
SST_VMIN, SST_VMAX = 4.5, 6.5   # map color scale
TS_YMIN, TS_YMAX = 1.5, 10.5    # timeseries y-axis — independent of the map's color scale, wide enough not to crop real excursions
CONTOURS_CSV = "askja_contours.csv"  # optional; skipped if missing

# --- Data archive -------------------------------------------------
# Every row the drifter ever sends is merged into one cumulative CSV
# (deduplicated on timestamp), and each day's raw API response is also
# kept verbatim. Both are committed to the repo by the workflow, so the
# full record survives even after the sensor dies and the API's
# days_ago window no longer reaches back to it.
DATA_DIR = "data"
ARCHIVE_CSV = os.path.join(DATA_DIR, f"drifter_{PLATFORM_ID}_all.csv")
RAW_DIR = os.path.join(DATA_DIR, "raw")
# First run only (no archive yet): ask the API for this many days, to
# backfill as much history as the server will give.
BACKFILL_DAYS = 400

# --- Voltage page --------------------------------------------------
VOLTAGE_COL = "Battery(volts)"   # column name from the API (spaces/case ignored; None = auto-detect)
VOLTAGE_CUTOFF = None     # e.g. 3.0 to draw a low-voltage line; None = no line
VOLTAGE_TREND_DAYS = 7

# Panels on the "Voltage & health" page, top to bottom. Add, remove or
# reorder entries here; ylim=None means an automatic, outlier-trimmed range.
HEALTH_PANELS = [
    {"col": VOLTAGE_COL, "label": "Battery (V)", "ylim": (6, 9), "trend": True, "height": 1.6},
    {"col": "SST(degC)", "label": "SST (°C)", "ylim": (0, 10)},
    {"col": "GPS-Latitude(deg)", "label": "Latitude (°)", "ylim": None},
    {"col": "GPS-Longitude(deg)", "label": "Longitude (°)", "ylim": None},
    {"col": dt.GAPS, "label": "Hours since\nprevious report"},
]

OUT_DIR = "docs"
ASSETS_DIR = os.path.join(OUT_DIR, "assets")
LOGOS_DIR = os.path.join(OUT_DIR, "assets/logos")
LOGO_COLUMNS = 3   # logos per row: 6 logos -> 2 rows of 3

# No filename list to maintain — any image file (.png/.jpg/.jpeg/.svg/
# .gif) placed in docs/assets/logos/ shows up automatically, in
# alphabetical order. Rename with a numeric prefix (1_imo.png,
# 2_hi.png, ...) if you want to control the display order; otherwise
# it's whatever order the filenames sort in.

def get_logo_files():
    """Any image file dropped into docs/assets/logos/ is picked up
    automatically — no code change needed to add/remove/rename a logo."""
    if not os.path.isdir(LOGOS_DIR):
        return []
    exts = ("*.png", "*.jpg", "*.jpeg", "*.svg", "*.gif")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(LOGOS_DIR, ext)))
    return sorted(os.path.basename(f) for f in files)

def main():
    os.makedirs(ASSETS_DIR, exist_ok=True)

    # --- 1. fetch & archive ------------------------------------------
    first_run = not os.path.isfile(ARCHIVE_CSV)
    fetch_days = BACKFILL_DAYS if first_run else DAYS_AGO
    fetch_error = None
    try:
        raw_text = dt.fetch_drifter_raw(PLATFORM_ID, fetch_days, API_URL,
                                        AUTH_USER, AUTH_PASS)
        dt.save_raw_snapshot(raw_text, RAW_DIR, PLATFORM_ID)
        fresh = dt.parse_drifter_csv(raw_text)
        print(f"Fetched {len(fresh)} row(s) (days_ago={fetch_days})")
    except Exception as e:
        # Server down / sensor dead: keep going with what's archived, so
        # the website still shows the last known data instead of breaking.
        fetch_error = str(e)
        fresh = dt.parse_drifter_csv("")
        print(f"Fetch failed ({e}); using the archive only.")

    archive, n_new = dt.update_archive(fresh, ARCHIVE_CSV)
    print(f"Archive: {len(archive)} row(s) total, {n_new} new -> {ARCHIVE_CSV}")
    if archive.empty:
        raise SystemExit("No data fetched and no archive yet - nothing to plot.")

    # --- 2. plotting window: last DAYS_AGO days of *available* data ---
    # (measured back from the last report, not from now, so the plots
    # keep showing the final weeks if the drifter goes silent)
    df = archive[archive.index >= archive.index.max() - pd.Timedelta(days=DAYS_AGO)].copy()
    df["sst_smooth"] = df["SST(degC)"].rolling(window=SMOOTH_WINDOW, center=True).mean()
    print(f"Plotting {len(df)} row(s), {df.index.min()} to {df.index.max()}")

    summary = dt.summarize_latest_temperature(
        df, window_hours=3, expected_interval_hours=3,
    )
    print(summary["text"])

    contours = None
    if os.path.isfile(CONTOURS_CSV):
        contours = dt.load_contours(CONTOURS_CSV)

    # --- plots, saved straight into docs/assets ---
    dt.plot_timeseries(
        df, smooth_window=SMOOTH_WINDOW,
        title=f"Drifter {PLATFORM_ID} \u2014 surface temperature",
        ylim=(TS_YMIN, TS_YMAX),  # independent fixed range, NOT tied to the map's color scale
        save=True, outfile=os.path.join(ASSETS_DIR, "timeseries.png"),
    )

    domain = dt.Domain.from_center(
        df["GPS-Longitude(deg)"].values, df["GPS-Latitude(deg)"].values,
        auto_buffer=True, auto_pad_frac=1.5, min_buffer_deg=0.055,
        buffer_west_deg=0.02, buffer_east_deg=0.09,
    )
    # This is a moored instrument, not a free drifter — it doesn't
    # actually move, so the map is centered on the median GPS position
    # (from_center) rather than fit to the spread of points (from_points).
    # auto_buffer=True also SIZES the view from the real cluster's own
    # (outlier-trimmed) spread, rather than a fixed guessed buffer_deg —
    # a generous fixed buffer can still reach far enough to pull a stray
    # point back into view even when centering is correct, which is
    # exactly what was happening here (buffer_deg=0.03 was wide enough
    # to still include a ~1.2km-away GPS glitch). auto_pad_frac scales
    # how much breathing room around the real cluster each of the three
    # maps below gets — overview widest, last-positions tightest — while
    # all three stay equally immune to the outlier itself.
    #
    # The earlier "everything combined breaks" bug was specifically the
    # manually-positioned colorbar (fig.canvas.draw() + get_position()) —
    # that's gone now, replaced with a plain ax= colorbar. So combining
    # temperature + contours + extreme markers into one map is safe again.
    #
    # extreme_threshold_std: was inherited at 5.0 (5 standard deviations)
    # from an earlier customization — that's an extremely rare event
    # statistically and was silently flagging zero points even on genuine
    # warm spells. Lowered to 1.0 (matching plot_timeseries's own
    # default) — note the baseline/std calculation includes the very
    # event being tested (exclude_first_days only trims the record's
    # start, not the middle), which dilutes a real signal's apparent
    # significance, especially in a shorter record — so 1.0 tends to be
    # needed in practice, not just statistically "notable" 2-3 sigma.
    dt.plot_map_simple(
        df, domain,
        title=f"Drifter {PLATFORM_ID} \u2014 overview",
        color_by_sst=True, vmin=SST_VMIN, vmax=SST_VMAX, alpha=0.7,
        show_colorbar=True, contours=contours,
        show_extreme=True, smooth_window=SMOOTH_WINDOW,
        extreme_threshold_std=3.0,
        extreme_marker="o", extreme_color="black", extreme_alpha=0.9,
        basemap="imo",
        save=True, outfile=os.path.join(ASSETS_DIR, "map_overview.png"),
    )

    zoom_domain = dt.Domain.from_center(
        df["GPS-Longitude(deg)"].values, df["GPS-Latitude(deg)"].values,
        auto_buffer=True, auto_pad_frac=0.8, min_buffer_deg=0.012,
    )
    dt.plot_map_simple(
        df, zoom_domain,
        title=f"Drifter {PLATFORM_ID} \u2014 zoom", figsize=(8, 6),
        color_by_sst=True, vmin=SST_VMIN, vmax=SST_VMAX, alpha=0.7,
        show_colorbar=True, contours=contours,
        show_extreme=True, smooth_window=SMOOTH_WINDOW,
        extreme_threshold_std=3.0,
        extreme_marker="o", extreme_color="black", extreme_alpha=0.7,
        basemap="imo",
        save=True, outfile=os.path.join(ASSETS_DIR, "map_zoom.png"),
    )

    n_last = 15
    last_df = df.iloc[-n_last:]
    # Centered on the mean position of just these last n_last points, as
    # requested — NOT the full record (that was the earlier behavior,
    # reasoned as "more data = more robust", but you want this view to
    # reflect specifically where the mooring has been most recently).
    last_domain = dt.Domain.from_center(
        last_df["GPS-Longitude(deg)"].values, last_df["GPS-Latitude(deg)"].values,
        center="mean", auto_buffer=True, auto_pad_frac=0.5,
    )
    dt.plot_map_simple(
        df, last_domain,
        title=f"Drifter {PLATFORM_ID} \u2014 last {n_last} positions",
        n_last=n_last, figsize=(7, 6),
        color_by_sst=True, vmin=SST_VMIN, vmax=SST_VMAX, alpha=0.7,
        show_colorbar=True, contours=contours, basemap="imo",
        show_recent_marker=True, recent_marker_size_factor=2.0,
        save=True, outfile=os.path.join(ASSETS_DIR, "map_last_positions.png"),
    )

    voltage_info = make_voltage_plots(archive)

    write_html(summary, archive, fetch_error)
    write_voltage_html(summary, archive, voltage_info)


def make_voltage_plots(archive):
    """Stacked health figure (voltage, SST, GPS, report gaps) from the
    FULL archive (whole deployment), for the second page."""
    col = dt.resolve_column(archive, VOLTAGE_COL) or dt.find_voltage_column(archive)
    info = {"col": col, "latest": None, "slope": None, "n_trend": 0}
    if col:
        s = archive[col].dropna()
        if not s.empty:
            info["latest"] = (s.index[-1], float(s.iloc[-1]))
            info["min"], info["max"] = float(s.min()), float(s.max())
            info["slope"], info["n_trend"] = dt.voltage_trend(
                archive, col, last_days=VOLTAGE_TREND_DAYS)
    else:
        print(f"No voltage column found. Columns: {list(archive.columns)}")

    panels = [dict(p, col=col) if p["col"] == VOLTAGE_COL else p for p in HEALTH_PANELS]
    dt.plot_health_panels(
        archive, panels, smooth_window=SMOOTH_WINDOW, trend_days=VOLTAGE_TREND_DAYS,
        expected_interval_hours=3,
        title=f"Drifter {PLATFORM_ID} \u2014 full record",
        save=True, outfile=os.path.join(ASSETS_DIR, "health.png"), show=False,
    )
    return info


PAGE_CSS = """
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; max-width: 900px;
          margin: 2rem auto; padding: 0 1rem; color: #222; }
  h1 { font-size: 1.6rem; }
  h2 { font-size: 1.2rem; margin-top: 2rem; }
  /* Logos: a grid of LOGO_COLUMNS per row (2 rows for 6 logos), each
     centred in its cell and scaled to fit, so the bar never runs wider
     than the page. */
  .logos { display: grid; grid-template-columns: repeat(var(--logo-cols, 3), 1fr);
           align-items: center; justify-items: center; gap: 1rem 2rem; margin-bottom: 1.25rem; }
  .logos img { max-height: 56px; max-width: 100%; width: auto; border: none; border-radius: 0;
               object-fit: contain; }
  nav.tabs { display: flex; gap: 0.25rem; border-bottom: 2px solid #ddd; margin: 1rem 0 1.25rem; }
  nav.tabs a { padding: 0.5rem 1rem; text-decoration: none; color: #555;
               border-radius: 6px 6px 0 0; margin-bottom: -2px; border: 2px solid transparent; }
  nav.tabs a:hover { color: #000; background: #f4f4f4; }
  nav.tabs a.active { color: #000; font-weight: 600; border-color: #ddd; border-bottom-color: #fff;
                      background: #fff; }
  .meta { color: #666; font-size: 0.9rem; margin-bottom: 1.5rem; }
  .summary { background: #f4f8fb; border-left: 4px solid #2b7de9; padding: 1rem 1.25rem;
              border-radius: 4px; margin-bottom: 1.5rem; font-size: 1.05rem; }
  .banner.warning { background: #fff3cd; border-left: 4px solid #e6a700; padding: 0.9rem 1.1rem;
                      border-radius: 4px; margin-bottom: 1.5rem; }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
           gap: 0.75rem; margin-bottom: 1.5rem; }
  .stat { background: #f7f7f7; border-radius: 6px; padding: 0.75rem 1rem; }
  .stat .v { font-size: 1.35rem; font-weight: 600; }
  .stat .k { font-size: 0.8rem; color: #666; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
  .grid figure { margin: 0; }
  figure { margin: 0 0 1.25rem; }
  img { width: 100%; border-radius: 6px; border: 1px solid #ddd; }
  figcaption { font-size: 0.85rem; color: #555; margin-top: 0.3rem; text-align: center; }
  @media (max-width: 700px) { .grid { grid-template-columns: 1fr; } .logos img { max-height: 34px; } .logos { gap: 0.75rem 1rem; } }
"""


def page_header(active, generated_at):
    """Logos + title + tab bar + meta lines, shared by every page."""
    logo_imgs = get_logo_files()
    logo_bar = ""
    if logo_imgs:
        imgs_html = "\n    ".join(
            f'<img src="assets/logos/{f}" alt="logo">' for f in logo_imgs
        )
        logo_bar = (f'<div class="logos" style="--logo-cols: {LOGO_COLUMNS}">'
                    f'\n    {imgs_html}\n  </div>')

    tabs = [("index.html", "Temperature"), ("voltage.html", "Voltage &amp; health")]
    nav = ""
    for href, label in tabs:
        cls = ' class="active"' if href == active else ""
        nav += f'<a href="{href}"{cls}>{label}</a>'
    return f"""{logo_bar}
  <h1>Askja Surface Drifter \u2014 Live Status</h1>
  <nav class="tabs">{nav}</nav>
  <div class="meta">Report generated {generated_at} \u00b7 refreshes automatically every 3 hours</div>
  <div class="meta">Participants: Angel Ruiz-Angulo, Mara Navarro-Buigues, Mathis Blache, Alyssa Pilkingon, Steffen Mischke, Denis Legrand, Ragnar \u00derastarson</div>"""


def page(title, active, generated_at, body):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="1800">
<title>{title}</title>
<style>{PAGE_CSS}</style>
</head>
<body>
  {page_header(active, generated_at)}
{body}
</body>
</html>
"""


def write_voltage_html(summary, archive, info):
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    col = info["col"]

    if info["latest"] is not None:
        t_last, v_last = info["latest"]
        slope = info["slope"]
        slope_txt = (f"{slope*1000:+.1f} mV/day" if slope is not None else "n/a")
        stats = f"""
  <div class="stats">
    <div class="stat"><div class="v">{v_last:.3f}</div><div class="k">latest {col}<br>{t_last:%Y-%m-%d %H:%M} UTC</div></div>
    <div class="stat"><div class="v">{slope_txt}</div><div class="k">trend, last {VOLTAGE_TREND_DAYS:g} days</div></div>
    <div class="stat"><div class="v">{info['min']:.3f} \u2013 {info['max']:.3f}</div><div class="k">min \u2013 max, full record</div></div>
    <div class="stat"><div class="v">{len(archive)}</div><div class="k">reports archived since<br>{archive.index.min():%Y-%m-%d}</div></div>
  </div>"""
    else:
        stats = f"""
  <div class="banner warning">No voltage column was found in the data. Columns received:
    {", ".join(archive.columns)}. Set <code>VOLTAGE_COL</code> in generate_report.py.</div>"""

    body = f"""{stats}
  <figure>
    <img src="assets/health.png" alt="Battery voltage, SST, GPS position and reporting gaps">
    <figcaption>Battery voltage (smoothed line and recent trend), SST, GPS position, and
    hours between reports (red = later than expected), over the whole deployment</figcaption>
  </figure>"""
    html = page("ASKJA Drifter \u2014 Voltage &amp; health", "voltage.html", generated_at, body)
    with open(os.path.join(OUT_DIR, "voltage.html"), "w") as f:
        f.write(html)
    print(f"Wrote {os.path.join(OUT_DIR, 'voltage.html')}")


def write_html(summary, archive=None, fetch_error=None):
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    stale_banner = ""
    if summary["is_stale"]:
        stale_banner = f"""
        <div class="banner warning">
          \u26a0\ufe0f No update in the last {summary['age_hours']:.1f}h \u2014 likely a
          satellite coverage gap (e.g. drifter too far north). Values
          below may be outdated.
        </div>"""
    if fetch_error:
        stale_banner += f"""
        <div class="banner warning">
          The data server could not be reached on this run; showing the
          last archived data.
        </div>"""

    body = f"""  {stale_banner}
  <div class="summary">{summary['text']}</div>

  <figure>
    <img src="assets/timeseries.png" alt="SST time series">
    <figcaption>Raw and smoothed sea surface temperature</figcaption>
  </figure>

  <div class="grid">
    <figure>
      <img src="assets/map_overview.png" alt="Overview map">
      <figcaption>Overview</figcaption>
    </figure>
    <figure>
      <img src="assets/map_zoom.png" alt="Zoomed map">
      <figcaption>Zoom</figcaption>
    </figure>
    <figure>
      <img src="assets/map_last_positions.png" alt="Last positions map">
      <figcaption>Most recent positions</figcaption>
    </figure>
  </div>"""
    html = page("ASKJA Drifter \u2014 Live Status", "index.html", generated_at, body)
    with open(os.path.join(OUT_DIR, "index.html"), "w") as f:
        f.write(html)
    print(f"Wrote {os.path.join(OUT_DIR, 'index.html')}")


if __name__ == "__main__":
    main()
