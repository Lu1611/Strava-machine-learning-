#Stage 3: Build strava_activity_features.csv  (one row per activity)

import os

import numpy as np
import pandas as pd

DATA, EXPORT = "data", "strava_export"
GAP_SECONDS = 10
DUBAI = pd.Timedelta(hours=4)        #timestamps are UTC

#time-series features
ts = pd.read_csv(os.path.join(DATA, "strava_timeseries_clean.csv"))
ts["timestamp"] = pd.to_datetime(ts["timestamp"], utc=True, format="ISO8601")

rows = []
for aid, g in ts.groupby("activity_id", sort=False):
    g = g.sort_values("timestamp")
    dt = g["timestamp"].diff().dt.total_seconds()
    moving_s = dt[(dt > 0) & (dt <= GAP_SECONDS)].sum()          #ignore paused gaps
    dist_km = g["distance_m"].iloc[-1] / 1000
    smooth_speed = g["speed_ms"].rolling(10, min_periods=5).mean()   #10 s average
    ele = g["elevation"].rolling(5, center=True, min_periods=1).median()  #remove GPS noise
    gain = ele.diff().clip(lower=0).sum()
    hr = g["heart_rate"].dropna()
    rows.append({
        "activity_id": aid,
        "activity_type": g["activity_type"].iloc[0],
        "start_utc": g["timestamp"].iloc[0],
        "distance_km": round(dist_km, 3),
        "moving_time_s": moving_s,
        "elapsed_time_s": (g["timestamp"].iloc[-1] - g["timestamp"].iloc[0]).total_seconds(),
        "avg_speed_ms": dist_km * 1000 / moving_s if moving_s > 0 else np.nan,
        "max_speed_ms": smooth_speed.max(),
        "avg_heart_rate": hr.mean() if len(hr) else np.nan,
        "max_heart_rate": hr.max() if len(hr) else np.nan,
        "elevation_gain_m": round(gain, 1),
        "data_source": "gpx",
    })
feat = pd.DataFrame(rows)

#summary-CSV fields
s = pd.read_csv(os.path.join(EXPORT, "activities.csv"))
s["Activity ID"] = s["Activity ID"].astype("int64")
extra = pd.DataFrame({
    "activity_id": s["Activity ID"],
    "calories": s["Calories"],
    "strava_relative_effort": s["Relative Effort"],
    "perceived_exertion": s["Perceived Exertion"],
    "total_steps": s["Total Steps"],
})
feat["activity_id"] = feat["activity_id"].astype("int64")
feat = feat.merge(extra, on="activity_id", how="left")

#the one activity with no GPS track (manual walk) -> use the CSV's own summary numbers.
have = set(feat["activity_id"])
missing = s[~s["Activity ID"].isin(have) & s["Filename"].notna()]
#only keeping ones that were not deliberately dropped (duplicate / 12-second run)
DROPPED = {20593583004, 12748945815}
missing = missing[~missing["Activity ID"].isin(DROPPED)]
man = pd.DataFrame({
    "activity_id": missing["Activity ID"],
    "activity_type": missing["Activity Type"],
    "start_utc": pd.to_datetime(missing["Activity Date"], format="%b %d, %Y, %I:%M:%S %p", utc=True),
    "distance_km": missing["Distance.1"] / 1000,
    "moving_time_s": missing["Moving Time"],
    "elapsed_time_s": missing["Elapsed Time.1"],
    "avg_speed_ms": missing["Average Speed"],
    "data_source": "csv_only",
}).merge(extra, on="activity_id", how="left")
feat = pd.concat([feat, man], ignore_index=True)

feat = feat.sort_values("start_utc").reset_index(drop=True)
feat["date"] = (feat["start_utc"] + DUBAI).dt.date
feat["moving_time_min"] = feat["moving_time_s"] / 60

#training_load: simple, explainable proxy = minutes of movement.
feat["training_load"] = feat["moving_time_min"]

w7, w28 = pd.Timedelta(days=7), pd.Timedelta(days=28)
out = {k: [] for k in ["weekly_run_distance_km", "weekly_training_frequency",
                       "weekly_load_min", "chronic_weekly_load_min", "acute_chronic_ratio",
                       "recovery_days", "consecutive_training_days"]}
dates = pd.to_datetime(feat["date"])
for i, r in feat.iterrows():
    t = r["start_utc"]
    last7 = feat[(feat["start_utc"] > t - w7) & (feat["start_utc"] <= t)]
    last28 = feat[(feat["start_utc"] > t - w28) & (feat["start_utc"] <= t)]
    out["weekly_run_distance_km"].append(last7.loc[last7.activity_type == "Run", "distance_km"].sum())
    out["weekly_training_frequency"].append(len(last7))
    out["weekly_load_min"].append(last7["training_load"].sum())
    chronic = last28["training_load"].sum() / 4
    out["chronic_weekly_load_min"].append(chronic)
    out["acute_chronic_ratio"].append(last7["training_load"].sum() / chronic if chronic > 0 else np.nan)
    #days since the previous activity (NaN for the very first one)
    out["recovery_days"].append((dates[i] - dates[i - 1]).days if i > 0 else np.nan)
    #consecutive calendar days with an activity, ending on this activity's date
    d, n = dates[i], 1
    prev = set(dates[:i])
    while d - pd.Timedelta(days=1) in prev:
        d -= pd.Timedelta(days=1)
        n += 1
    out["consecutive_training_days"].append(n)
for k, v in out.items():
    feat[k] = v

first = feat["start_utc"].iloc[0]
feat.loc[feat["start_utc"] < first + w28, "acute_chronic_ratio"] = np.nan

cols = ["activity_id", "activity_type", "date", "distance_km", "moving_time_min",
        "elapsed_time_s", "avg_speed_ms", "max_speed_ms", "avg_heart_rate", "max_heart_rate",
        "elevation_gain_m", "calories", "strava_relative_effort", "perceived_exertion",
        "total_steps", "training_load", "weekly_run_distance_km", "weekly_training_frequency",
        "weekly_load_min", "acute_chronic_ratio", "recovery_days",
        "consecutive_training_days", "data_source"]
feat = feat[cols].round(3)
feat.to_csv(os.path.join(DATA, "strava_activity_features.csv"), index=False)

pd.set_option("display.width", 250)
print(feat[["activity_id", "activity_type", "date", "distance_km", "moving_time_min",
            "avg_speed_ms", "avg_heart_rate", "weekly_run_distance_km",
            "weekly_training_frequency", "recovery_days"]].to_string(index=False))
print(f"\n{len(feat)} activities saved to data/strava_activity_features.csv")
print("\nMissing values per column (these are real gaps, left empty on purpose):")
print(feat.isna().sum()[feat.isna().sum() > 0].to_string())
