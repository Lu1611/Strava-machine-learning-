
#Stage 2: Clean strava_timeseries.csv

import math
import os

import numpy as np
import pandas as pd

DATA = "data"

#20593583004 is the same Oct 12 run as 20556473731
#(identical heart-rate stream), recorded twice. 12748945815 is only 11 points / 12 s.
DROP_IDS = {
    20593583004: "duplicate of 20556473731",
    12748945815: "only 12 seconds long",
}

MAX_SPEED = {"Run": 8.0, "Walk": 4.0, "Ride": 20.0}   # Ride 20 m/s = 72 km/h

GAP_SECONDS = 10   #a jump of more than 10 s between samples = recording was paused


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def add_motion(df):
    """Recompute step distance/speed from GPS, and number the recording segments."""
    dt = df["timestamp"].diff().dt.total_seconds()
    step = haversine_m(df["latitude"].shift(), df["longitude"].shift(),
                       df["latitude"], df["longitude"])
    df["segment"] = (dt > GAP_SECONDS).cumsum()          # new number after each pause
    paused = dt > GAP_SECONDS                            # first point after a pause
    step = step.where(~paused & (dt > 0))                # don't count distance across a pause
    df["speed_ms"] = step / dt
    df["distance_m"] = step.fillna(0).cumsum()
    return df


df = pd.read_csv(os.path.join(DATA, "strava_timeseries.csv"))
#some files have fractional seconds and some don't, so parse explicitly
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601")
df = df.drop(columns=["derived_distance_m", "derived_speed_ms"])   #recomputing below
report, cleaned = [], []

for aid, g in df.groupby("activity_id", sort=False):
    row = {"activity_id": aid, "type": g["activity_type"].iloc[0], "rows_in": len(g)}
    if aid in DROP_IDS:
        row.update(rows_out=0, spikes_removed=0, note="DROPPED: " + DROP_IDS[aid])
        report.append(row)
        continue

    g = g.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    limit = MAX_SPEED[row["type"]]

    removed = 0
    for _ in range(10):                      #repeat: removing a bad point can expose another
        g = add_motion(g)
        bad = g["speed_ms"] > limit
        if not bad.any():
            break
        removed += int(bad.sum())
        g = g[~bad].reset_index(drop=True)

    g["activity_type"] = row["type"]
    row.update(rows_out=len(g), spikes_removed=removed,
               gaps=int(g["segment"].max()),
               distance_km=round(g["distance_m"].iloc[-1] / 1000, 2),
               note="ok")
    report.append(row)
    cleaned.append(g)

clean = pd.concat(cleaned, ignore_index=True)
clean.to_csv(os.path.join(DATA, "strava_timeseries_clean.csv"), index=False)
rep = pd.DataFrame(report)
rep.to_csv(os.path.join(DATA, "cleaning_report.csv"), index=False)
print(rep.to_string(index=False))
print(f"\nRows before: {len(df):,}   after: {len(clean):,}")
print("Saved data/strava_timeseries_clean.csv and data/cleaning_report.csv")
