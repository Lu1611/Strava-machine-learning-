
# Stage 1: Inspect Strava GPX files and convert them into strava_timeseries.csv
import gzip
import math
import os
import xml.etree.ElementTree as ET
from datetime import datetime

import pandas as pd

EXPORT_DIR = "strava_export"
OUT_DIR = "data"
os.makedirs(OUT_DIR, exist_ok=True)


def local(tag):
    """Strip the XML namespace: '{http://...}trkpt' -> 'trkpt'."""
    return tag.split("}")[-1]


def read_gpx(path):
    """Return (sport_type, list_of_point_dicts). Handles .gpx and .gpx.gz."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        root = ET.fromstring(f.read())

    sport = None
    points = []
    for el in root.iter():
        name = local(el.tag)
        if name == "type" and sport is None:
            sport = el.text
        elif name == "trkpt":
            p = {"latitude": float(el.get("lat")), "longitude": float(el.get("lon"))}
            for child in el.iter():  # also looks inside <extensions>
                cname = local(child.tag)
                if cname == "ele":
                    p["elevation"] = float(child.text)
                elif cname == "time":
                    p["timestamp"] = pd.to_datetime(child.text, utc=True)
                elif cname == "hr":
                    p["heart_rate"] = int(child.text)
                elif cname == "cad":
                    p["cadence"] = int(child.text)   # none in your files, kept in case
            points.append(p)
    return sport, points


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


#Load the summary CSV to map file -> activity ID
summary = pd.read_csv(os.path.join(EXPORT_DIR, "activities.csv"))
#CSV has duplicate column names, so pandas renames them (Distance, Distance.1 ...)
summary = summary[["Activity ID", "Activity Date", "Activity Type", "Filename"]]
summary.columns = ["activity_id", "activity_date", "activity_type", "filename"]
summary = summary.dropna(subset=["filename"])

inventory, frames = [], []

for _, row in summary.iterrows():
    path = os.path.join(EXPORT_DIR, row["filename"])
    if not os.path.exists(path):
        inventory.append({"activity_id": row["activity_id"], "file": row["filename"],
                          "status": "FILE MISSING"})
        continue

    sport, pts = read_gpx(path)
    df = pd.DataFrame(pts)

    inv = {"activity_id": row["activity_id"], "file": row["filename"],
           "csv_type": row["activity_type"], "gpx_type": sport,
           "n_points": len(df)}
    if df.empty:
        inv["status"] = "NO TRACK DATA (manual activity?)"
        inventory.append(inv)
        continue

    df = df.sort_values("timestamp").reset_index(drop=True)
    inv.update({
        "has_heart_rate": "heart_rate" in df,
        "n_heart_rate": int(df["heart_rate"].notna().sum()) if "heart_rate" in df else 0,
        "has_cadence": "cadence" in df,
        "has_elevation": "elevation" in df,
        "start": df["timestamp"].iloc[0],
        "end": df["timestamp"].iloc[-1],
        "median_sample_gap_s": df["timestamp"].diff().dt.total_seconds().median(),
        "status": "OK",
    })
    inventory.append(inv)

    # elapsed seconds since the first sample
    df["elapsed_time"] = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()

    step = [0.0] + [haversine_m(a.latitude, a.longitude, b.latitude, b.longitude)
                    for a, b in zip(df.itertuples(), df.iloc[1:].itertuples())]
    df["derived_step_m"] = step
    df["derived_distance_m"] = df["derived_step_m"].cumsum()
    dt = df["elapsed_time"].diff()
    df["derived_speed_ms"] = (df["derived_step_m"] / dt).where(dt > 0)

    df.insert(0, "activity_id", row["activity_id"])
    df.insert(1, "activity_type", row["activity_type"])
    frames.append(df)

inv_df = pd.DataFrame(inventory)
inv_df.to_csv(os.path.join(OUT_DIR, "gpx_inventory.csv"), index=False)

ts = pd.concat(frames, ignore_index=True)
cols = [c for c in ["activity_id", "activity_type", "timestamp", "elapsed_time",
                    "latitude", "longitude", "elevation", "heart_rate", "cadence",
                    "derived_distance_m", "derived_speed_ms"] if c in ts.columns]
ts[cols].to_csv(os.path.join(OUT_DIR, "strava_timeseries.csv"), index=False)

print(inv_df.to_string(index=False))
print(f"\nWrote {len(ts):,} rows from {len(frames)} activities -> {OUT_DIR}/strava_timeseries.csv")
print("Columns:", cols)
