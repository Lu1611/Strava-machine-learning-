import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
IN_FILE = BASE / "strava_data.csv"
OUT_FILE = BASE / "strava_data_clean.csv"

# Thresholds (adjust if needed)
MAX_ELAPSED_MIN = 1000      # longer than ~16.7 h treated as a forgotten/paused recording
MIN_HEARTRATE = 40          # average HR below this is a sensor error
MAX_SPEED = 40              # average speed above this (km/h assumed) on rides/runs is a GPS glitch

df = pd.read_csv(IN_FILE)
log = {"rows_start": len(df)}

# 1. Text and dates
df["name"] = df["name"].str.strip()
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"])

# 2. Remove exact duplicates
before = len(df)
df = df.drop_duplicates()
log["duplicates_removed"] = before - len(df)

# 3. Drop rows with zero moving time (no usable activity)
before = len(df)
df = df[df["moving_time"] > 0]
log["zero_moving_time_removed"] = before - len(df)

# 4. Drop GPS glitches (impossible speeds)
before = len(df)
df = df[~(df["average_speed"] > MAX_SPEED)]
log["speed_glitches_removed"] = before - len(df)

# 5. Elapsed time outliers: keep the row, blank the bad value
mask = df["elapsed_time"] > MAX_ELAPSED_MIN
log["elapsed_time_set_nan"] = int(mask.sum())
df.loc[mask, "elapsed_time"] = np.nan

# 6. Sensor errors: blank, do not drop the activity
mask = df["average_heartrate"] < MIN_HEARTRATE
log["heartrate_set_nan"] = int(mask.sum())
df.loc[mask, "average_heartrate"] = np.nan

# Zeros that really mean "no data"
for col in ["average_watts", "weighted_average_watts", "kilojoules", "average_cadence"]:
    mask = df[col] == 0
    log[f"{col}_zero_set_nan"] = int(mask.sum())
    df.loc[mask, col] = np.nan

# 7. Power metrics only exist for rides: leave NaN elsewhere (do NOT impute)
# 8. Consistent categories
df["sport_type"] = df["sport_type"].astype("category")
df["time_bins"] = df["time_bins"].astype("category")

# 9. Zero-distance activities: flag instead of deleting (gym, workouts are legitimate)
df["zero_distance"] = df["distance"] == 0
log["zero_distance_flagged"] = int(df["zero_distance"].sum())

# 10. Sort oldest to newest and save
df = df.sort_values("date").reset_index(drop=True)
log["rows_end"] = len(df)
df.to_csv(OUT_FILE, index=False)

print("Cleaning log")
for k, v in log.items():
    print(f"  {k}: {v}")
print("\nRemaining missing values:")
print(df.isna().sum()[df.isna().sum() > 0])