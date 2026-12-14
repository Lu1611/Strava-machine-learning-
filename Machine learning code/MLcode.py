import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent


def load_private_inputs():
    parser = argparse.ArgumentParser(description="Evaluate Strava activities")
    parser.add_argument("--encrypted-dir", type=Path, help="Directory of encrypted CSVs")
    parser.add_argument("--key", type=Path, help="Path to the Fernet key")
    args = parser.parse_args()
    if bool(args.encrypted_dir) != bool(args.key):
        parser.error("Supply --encrypted-dir and --key together.")

    files = ("strava_activity_features.csv", "gpx_inventory.csv",
             "cleaning_report.csv", "strava_timeseries_clean.csv")
    if args.key is None:
        return [pd.read_csv(BASE_DIR / name) for name in files]

    from cryptography.fernet import Fernet, InvalidToken

    frames = []
    try:
        cipher = Fernet(args.key.read_bytes().strip())
        for name in files:
            path = args.encrypted_dir / (name + ".fernet")
            data = cipher.decrypt(path.read_bytes())
            frames.append(pd.read_csv(BytesIO(data)))
    except InvalidToken:
        parser.error(f"Cannot verify {name}. Check the key and encrypted file.")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return frames


pub = pd.read_csv(BASE_DIR / "strava_data_clean.csv")
MILES_TO_KM = 1.609344
FEET_TO_M = 0.3048
MPH_TO_MS = 0.44704

public_std = pd.DataFrame({
    "distance_km": pd.to_numeric(pub["distance"], errors="coerce") * MILES_TO_KM,
    "moving_time_min": pd.to_numeric(pub["moving_time"], errors="coerce"),
    "elapsed_time_min": pd.to_numeric(pub["elapsed_time"], errors="coerce"),
    "elevation_gain_m": pd.to_numeric(pub["total_elevation_gain"], errors="coerce") * FEET_TO_M,
    "avg_speed_ms": pd.to_numeric(pub["average_speed"], errors="coerce") * MPH_TO_MS,
    "avg_heart_rate": pd.to_numeric(pub["average_heartrate"], errors="coerce"),
    "sport_label": pub["sport_type"].astype(str).str.strip(),
})

valid_sports = {"Run", "Ride", "Walk"}
train_df = public_std[public_std["sport_label"].isin(valid_sports)].copy()

feat, inv, rep, ts_clean = load_private_inputs()

for df in (feat, inv, rep, ts_clean):
    df["activity_id"] = df["activity_id"].astype("int64")

ts_agg = ts_clean.groupby("activity_id", as_index=False).agg(
    clean_rows=("timestamp", "count"),
    clean_speed_mean=("speed_ms", "mean"),
    clean_hr_mean=("heart_rate", "mean"),
)

private_test = (
    feat.merge(inv[["activity_id", "csv_type", "n_points", "median_sample_gap_s"]], on="activity_id", how="left")
    .merge(rep[["activity_id", "spikes_removed", "gaps"]], on="activity_id", how="left")
    .merge(ts_agg, on="activity_id", how="left")
)

private_std = pd.DataFrame({
    "activity_id": private_test["activity_id"],
    "distance_km": private_test["distance_km"],
    "moving_time_min": private_test["moving_time_min"],
    "elapsed_time_min": private_test["elapsed_time_s"] / 60.0,
    "elevation_gain_m": private_test["elevation_gain_m"],
    "avg_speed_ms": private_test["avg_speed_ms"].fillna(private_test["clean_speed_mean"]),
    "avg_heart_rate": private_test["avg_heart_rate"].fillna(private_test["clean_hr_mean"]),
    "sport_label": private_test["activity_type"].astype(str).str.strip(),
    "spikes_removed": private_test["spikes_removed"],
    "gaps": private_test["gaps"],
})

private_std = private_std[private_std["sport_label"].isin(valid_sports)].copy()


def build_shared_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["distance_km"] = df["distance_km"]
    X["moving_time_min"] = df["moving_time_min"]
    X["elapsed_time_min"] = df["elapsed_time_min"]
    X["elevation_gain_m"] = df["elevation_gain_m"]
    X["avg_speed_ms"] = df["avg_speed_ms"]
    X["avg_heart_rate"] = df["avg_heart_rate"]
    X["moving_ratio"] = df["moving_time_min"] / df["elapsed_time_min"].replace(0, np.nan)
    X["pace_min_per_km"] = df["moving_time_min"] / df["distance_km"].replace(0, np.nan)
    X["elev_per_km"] = df["elevation_gain_m"] / df["distance_km"].replace(0, np.nan)
    return X


X_train = build_shared_features(train_df)
y_train = train_df["sport_label"]

X_test = build_shared_features(private_std)
y_test = private_std["sport_label"]

clf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("rf", RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        class_weight="balanced",
        random_state=42
    ))
])

clf.fit(X_train, y_train)
preds = clf.predict(X_test)

print(f"Trained on public rows: {len(X_train)} | Tested on private activities: {len(X_test)}")
print(f"Macro F1 on Private Set: {f1_score(y_test, preds, average='macro'):.3f}\n")
print(classification_report(y_test, preds, digits=3))

results = private_std[["activity_id", "sport_label", "distance_km", "avg_speed_ms", "spikes_removed", "gaps"]].copy()
results["predicted"] = preds
results["correct"] = results["sport_label"] == results["predicted"]
print("\nMisclassified private activities:")
print(results[~results["correct"]].to_string(index=False))
