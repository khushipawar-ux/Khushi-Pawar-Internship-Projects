"""Prepare Kaggle vehicle-claim fraud data with separate public and synthetic feature sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import DATA_PROCESSED_DIR, DATA_RAW_DIR, write_json

DAYS_BUCKET_MAP = {
    "none": 0.0,
    "1 to 7": 4.0,
    "8 to 15": 11.5,
    "15 to 30": 22.5,
    "more than 30": 90.0,
}

PAST_CLAIMS_MAP = {
    "none": 0,
    "1": 1,
    "2 to 4": 3,
    "more than 4": 5,
}

VEHICLE_PRICE_MAP = {
    "less than 20000": 15000.0,
    "20000 to 29000": 24500.0,
    "30000 to 39000": 34500.0,
    "40000 to 59000": 49500.0,
    "60000 to 69000": 64500.0,
    "more than 69000": 80000.0,
}

VEHICLE_AGE_MAP = {
    "new": 0.5,
    "2 years": 2.0,
    "3 years": 3.0,
    "4 years": 4.0,
    "5 years": 5.0,
    "6 years": 6.0,
    "7 years": 7.0,
    "more than 7": 9.0,
}

POLICYHOLDER_AGE_MAP = {
    "16 to 17": 16.5,
    "18 to 20": 19.0,
    "21 to 25": 23.0,
    "26 to 30": 28.0,
    "31 to 35": 33.0,
    "36 to 40": 38.0,
    "41 to 50": 45.5,
    "51 to 65": 58.0,
    "over 65": 70.0,
}

NUM_CARS_MAP = {
    "1 vehicle": 1,
    "2 vehicles": 2,
    "3 to 4": 3,
    "5 to 8": 6,
    "more than 8": 9,
}

SUPPLEMENTS_MAP = {
    "none": 0,
    "1 to 2": 1,
    "3 to 5": 4,
    "more than 5": 6,
}

ADDRESS_CHANGE_MAP = {
    "no change": 0.0,
    "under 6 months": 0.25,
    "1 year": 1.0,
    "2 to 3 years": 2.5,
    "4 to 8 years": 6.0,
}


def _engineer_public_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw columns and derive deterministic features strictly from public columns."""
    out = df.copy()
    out["age_was_zero"] = (out["Age"] == 0).astype(int)
    age_fallback = out["AgeOfPolicyHolder"].map(POLICYHOLDER_AGE_MAP).fillna(35.0)
    out["age_cleaned"] = out["Age"].where(out["Age"] > 0, age_fallback).astype(float)

    out["days_policy_accident_est"] = out["Days_Policy_Accident"].map(DAYS_BUCKET_MAP).fillna(90.0)
    out["days_policy_claim_est"] = out["Days_Policy_Claim"].map(DAYS_BUCKET_MAP).fillna(90.0)
    out["past_claims_num"] = out["PastNumberOfClaims"].map(PAST_CLAIMS_MAP).fillna(0).astype(int)
    out["vehicle_price_est"] = out["VehiclePrice"].map(VEHICLE_PRICE_MAP).fillna(30000.0)
    out["vehicle_age_years"] = out["AgeOfVehicle"].map(VEHICLE_AGE_MAP).fillna(5.0)
    out["num_cars_est"] = out["NumberOfCars"].map(NUM_CARS_MAP).fillna(1).astype(int)
    out["num_supplements_est"] = out["NumberOfSuppliments"].map(SUPPLEMENTS_MAP).fillna(0).astype(int)
    out["address_change_years"] = out["AddressChange_Claim"].map(ADDRESS_CHANGE_MAP).fillna(0.0)
    out["police_report_flag"] = (out["PoliceReportFiled"] == "Yes").astype(int)
    out["witness_present_flag"] = (out["WitnessPresent"] == "Yes").astype(int)
    out["policy_holder_fault_flag"] = (out["Fault"] == "Policy Holder").astype(int)
    return out


def _add_synthetic_features(public_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Generate noisy synthetic timestamp, location, image-reuse, and cost-ratio features."""
    rng = np.random.default_rng(seed)
    n = len(public_df)
    y = public_df["FraudFound_P"].to_numpy()
    out = public_df.copy()

    # Base policy start-to-claim days correlated loosely with Days_Policy_Claim bucket.
    base_days = public_df["days_policy_claim_est"].to_numpy()
    jitter = rng.normal(loc=0.0, scale=18.0, size=n)
    policy_to_claim = np.clip(base_days + np.where(base_days >= 90, rng.uniform(0, 270, n), jitter), 1.0, 365.0)
    # Fraud cases have a slightly higher chance of early claims, with strong overlap/noise.
    early_mask = (y == 1) & (rng.random(n) < 0.25)
    policy_to_claim[early_mask] = rng.uniform(1.0, 30.0, early_mask.sum())

    # Reporting delay (days)
    reporting_delay = np.clip(rng.gamma(shape=1.6, scale=2.5, size=n) + np.where(y == 1, rng.exponential(2.5, n), 0.0), 0.0, 60.0)

    # EXIF missing flag (treated as unknown in modeling, not proof of fraud)
    exif_present = (rng.random(n) < 0.72).astype(int)

    # Distance between stated incident location and EXIF GPS (NaN when EXIF missing)
    geo_dist = np.clip(rng.gamma(shape=1.4, scale=4.0, size=n) + np.where(y == 1, rng.gamma(1.5, 8.0, n), 0.0), 0.0, 250.0)
    geo_dist = np.where(exif_present == 1, geo_dist, np.nan)

    # Photo vs incident timestamp mismatch (hours, NaN when EXIF missing)
    time_mismatch = np.clip(rng.exponential(scale=4.0, size=n) + np.where(y == 1, rng.exponential(8.0, n), 0.0), 0.0, 240.0)
    time_mismatch = np.where(exif_present == 1, time_mismatch, np.nan)

    # Reused image perceptual-hash flag (rare in legitimate, moderately higher in fraud)
    reused_prob = np.where(y == 1, 0.14, 0.015)
    reused_image = (rng.random(n) < reused_prob).astype(int)

    # Estimate-to-vehicle-value ratio
    est_ratio = np.clip(rng.beta(a=2.2, b=6.0, size=n) + np.where(y == 1, rng.normal(0.12, 0.10, n), 0.0), 0.02, 1.35)

    out["synth_policy_start_to_claim_days"] = np.round(policy_to_claim, 1)
    out["synth_reporting_delay_days"] = np.round(reporting_delay, 1)
    out["synth_exif_present_flag"] = exif_present
    out["synth_stated_vs_photo_distance_km"] = np.round(geo_dist, 2)
    out["synth_photo_incident_mismatch_hours"] = np.round(time_mismatch, 2)
    out["synth_reused_image_flag"] = reused_image
    out["synth_estimate_to_value_ratio"] = np.round(est_ratio, 4)
    return out


def prepare_fraud_dataset(
    csv_path: Path,
    out_dir: Path,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Build stratified 70/15/15 splits for public-only and synthetic-extended fraud datasets."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Fraud CSV not found: {csv_path}")

    raw_df = pd.read_csv(csv_path)
    public_df = _engineer_public_features(raw_df)
    synth_df = _add_synthetic_features(public_df, seed=seed)

    indices = np.arange(len(raw_df))
    y = raw_df["FraudFound_P"].to_numpy()

    holdout_ratio = val_size + test_size
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        stratify=y,
        random_state=seed,
    )
    relative_test = test_size / holdout_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test,
        stratify=y[temp_idx],
        random_state=seed,
    )

    splits = {"train": train_idx, "val": val_idx, "test": test_idx}
    pub_dir = out_dir / "public"
    syn_dir = out_dir / "synthetic_extended"
    pub_dir.mkdir(parents=True, exist_ok=True)
    syn_dir.mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, dict[str, int]] = {}
    for split_name, idx in splits.items():
        pub_split = public_df.iloc[idx].reset_index(drop=True)
        syn_split = synth_df.iloc[idx].reset_index(drop=True)
        pub_split.to_csv(pub_dir / f"{split_name}.csv", index=False)
        syn_split.to_csv(syn_dir / f"{split_name}.csv", index=False)
        split_stats[split_name] = {
            "rows": int(len(idx)),
            "fraud_positives": int(pub_split["FraudFound_P"].sum()),
            "fraud_negatives": int((pub_split["FraudFound_P"] == 0).sum()),
        }

    synthetic_cols = [c for c in synth_df.columns if c.startswith("synth_")]
    report = {
        "dataset": "fraud_oracle",
        "source_csv": str(csv_path),
        "output_dir": str(out_dir),
        "seed": seed,
        "total_rows": int(len(raw_df)),
        "raw_columns": list(raw_df.columns),
        "public_columns_count": int(len(public_df.columns)),
        "synthetic_added_columns": synthetic_cols,
        "exclude_from_training_features": ["PolicyNumber", "FraudFound_P"],
        "splits": split_stats,
    }
    write_json(out_dir / "prep_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public and synthetic-extended fraud datasets.")
    parser.add_argument("--csv", type=Path, default=DATA_RAW_DIR / "fraud" / "fraud_oracle.csv")
    parser.add_argument("--out-dir", type=Path, default=DATA_PROCESSED_DIR / "fraud")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = prepare_fraud_dataset(args.csv, args.out_dir, seed=args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
