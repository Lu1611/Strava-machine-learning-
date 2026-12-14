import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
IN_FILE = BASE / "strava_data.csv"
OUT_FILE = BASE / "strava_data_clean.csv"

MAX_ELAPSED_MIN = 1000      
MIN_HEARTRATE = 40          
MAX_SPEED = 40              

df = pd.read_csv(IN_FILE)
log = {"rows_start": len(df)}

df["name"] = df["name"].str.strip()
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"])

before = len(df)
df = df.drop_duplicates()
log["duplicates_removed"] = before - len(df)

before = len(df)
df = df[df["moving_time"] > 0]
log["zero_moving_time_removed"] = before - len(df)

before = len(df)
df = df[~(df["average_speed"] > MAX_SPEED)]
log["speed_glitches_removed"] = before - len(df)

mask = df["elapsed_time"] > MAX_ELAPSED_MIN
log["elapsed_time_set_nan"] = int(mask.sum())
df.loc[mask, "elapsed_time"] = np.nan

mask = df["average_heartrate"] < MIN_HEARTRATE
log["heartrate_set_nan"] = int(mask.sum())
df.loc[mask, "average_heartrate"] = np.nan

for col in ["average_watts", "weighted_average_watts", "kilojoules", "average_cadence"]:
    mask = df[col] == 0
    log[f"{col}_zero_set_nan"] = int(mask.sum())
    df.loc[mask, col] = np.nan

df["sport_type"] = df["sport_type"].astype("category")
df["time_bins"] = df["time_bins"].astype("category")

df["zero_distance"] = df["distance"] == 0
log["zero_distance_flagged"] = int(df["zero_distance"].sum())

df = df.sort_values("date").reset_index(drop=True)
log["rows_end"] = len(df)
df.to_csv(OUT_FILE, index=False)

print("Cleaning log")
for k, v in log.items():
    print(f"  {k}: {v}")
print("\nRemaining missing values:")
print(df.isna().sum()[df.isna().sum() > 0])