#Stage 4: Explore strava_activity_features.csv with charts

import os

import matplotlib
matplotlib.use("Agg")                     #saves files without opening a window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid")

df = pd.read_csv("data/strava_activity_features.csv", parse_dates=["date"])
df["pace_min_km"] = 1000 / df["avg_speed_ms"] / 60          # running/walking pace
df["week"] = df["date"].dt.to_period("W").dt.start_time
df["month"] = df["date"].dt.to_period("M").dt.start_time

# activities per month, by type
m = df.groupby(["month", "activity_type"]).size().unstack(fill_value=0)
m.plot(kind="bar", stacked=True, figsize=(11, 4), width=0.8)
plt.title("Activities per month")
plt.xlabel("")
plt.xticks(labels=[d.strftime("%b %y") for d in m.index], ticks=range(len(m)), rotation=60)
plt.tight_layout(); plt.savefig("figures/1_activities_per_month.png", dpi=150); plt.close()

#weekly running distance (all calendar weeks, empty weeks = 0)
runs = df[df["activity_type"] == "Run"]
weekly = runs.groupby("week")["distance_km"].sum()
full = pd.date_range(weekly.index.min(), weekly.index.max(), freq="W-MON")
weekly = weekly.reindex(full, fill_value=0)
plt.figure(figsize=(11, 4))
plt.bar(weekly.index, weekly.values, width=5)
plt.title("Weekly running distance (km)  -  note the long gaps with no running")
plt.ylabel("km")
plt.tight_layout(); plt.savefig("figures/2_weekly_run_distance.png", dpi=150); plt.close()

#the recent block in detail
recent = df[df["date"] >= "2026-10-01"]
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax[0].bar(recent["date"], recent["distance_km"], color=recent["activity_type"].map(
    {"Run": "#1f77b4", "Walk": "#2ca02c", "Ride": "#ff7f0e"}))
ax[0].set_ylabel("distance per activity (km)")
ax[0].set_title("Oct - Nov 2026: each activity (blue = run, green = walk)")
ax[1].plot(recent["date"], recent["weekly_run_distance_km"], marker="o")
ax[1].set_ylabel("running km in last 7 days")
plt.tight_layout(); plt.savefig("figures/3_recent_block.png", dpi=150); plt.close()

#heart rate (only the 10 activities that have it)
hr = df.dropna(subset=["avg_heart_rate"])
plt.figure(figsize=(7, 5))
sns.scatterplot(data=hr, x="pace_min_km", y="avg_heart_rate", size="distance_km", legend="brief")
plt.title(f"Average heart rate vs pace ({len(hr)} runs with HR)")
plt.xlabel("pace (min/km, lower = faster)"); plt.ylabel("average HR (bpm)")
plt.tight_layout(); plt.savefig("figures/4_hr_vs_pace.png", dpi=150); plt.close()

#rest days between activities
plt.figure(figsize=(7, 4))
sns.histplot(df["recovery_days"].dropna().clip(upper=30), bins=range(0, 32), color="#555")
plt.title("Days since previous activity (capped at 30)")
plt.xlabel("days"); plt.tight_layout()
plt.savefig("figures/5_recovery_days.png", dpi=150); plt.close()

#text summary
print("Activities by type:\n", df["activity_type"].value_counts().to_string())
print("\nRuns: median distance %.1f km, median pace %.1f min/km" %
      (runs["distance_km"].median(), runs["pace_min_km"].median() if "pace_min_km" in runs else float("nan")))
print("Longest run: %.1f km on %s" % (runs["distance_km"].max(),
      runs.loc[runs["distance_km"].idxmax(), "date"].date()))
print("Max weekly running distance: %.1f km" % df["weekly_run_distance_km"].max())
print("Activities with >1 day streak: %d" % (df["consecutive_training_days"] > 1).sum())
print("Max consecutive training days: %d" % df["consecutive_training_days"].max())
print("\nBlock since 2026-10-01: %d activities in %d days" %
      (len(recent), (recent["date"].max() - recent["date"].min()).days + 1))
print("Saved charts in figures/")
