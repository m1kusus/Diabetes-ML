import json
import os
import joblib
import numpy as np
import pandas as pd

CONFIG_PATH = "models/deploy_config.json"

MAX_BOUNDS = {
    "Pregnancies": 25,
    "Glucose": 600,
    "BloodPressure": 250,
    "SkinThickness": 120,
    "Insulin": 1000,
    "BMI": 100,
    "DiabetesPedigreeFunction": 5.0,
    "Age": 120,
}

if not os.path.exists(CONFIG_PATH):
    print(f"Error: {CONFIG_PATH} not found. Run finalize_results.py first.")
    raise SystemExit(1)

with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

model_name = config["model_name"]
model_path = config["model_path"]
threshold = float(config["threshold"])
features = config["features"]
invalid_zero_cols = set(config["invalid_zero_cols"])
train_medians = config.get("train_medians", {})

if not os.path.exists(model_path):
    print(f"Error: Model file not found at {model_path}")
    raise SystemExit(1)

model = joblib.load(model_path)

print("=" * 54)
print("          DIABETES RISK SCREENING SYSTEM")
print("=" * 54)
print(f"Model:     {model_name} (Tuned)")
print(f"Threshold: {threshold:.3f} ({threshold * 100:.0f}% screening cutoff)")
print("\nEnter measurements below.")
print("For Glucose/BP/SkinThickness/Insulin/BMI, enter 0 or leave")
print("blank if unknown (imputed using the training-set median).\n")

values = []
imputed_cols = []

for feature in features:
    max_val = MAX_BOUNDS.get(feature)
    while True:
        raw = input(f"{feature}: ").strip()

        if feature in invalid_zero_cols and raw == "":
            median_hint = train_medians.get(feature, "training median")
            print(f"  -> Blank treated as missing; will impute {median_hint}.")
            values.append(np.nan)
            imputed_cols.append(feature)
            break

        try:
            val = float(raw)
        except ValueError:
            print("  -> Please enter a valid number.")
            continue

        if not np.isfinite(val):
            print("  -> Please enter a finite number.")
            continue

        if feature == "Age" and val <= 0:
            print("  -> Age must be greater than 0.")
            continue

        if val < 0:
            print("  -> Value cannot be negative.")
            continue

        if max_val is not None and val > max_val:
            print(f"  -> Value looks unrealistic for {feature} (max allowed: {max_val}). Please re-enter.")
            continue

        if feature in invalid_zero_cols and val == 0:
            median_hint = train_medians.get(feature, "training median")
            print(
                f"  -> 0 is invalid for {feature}; treated as missing and "
                f"imputed with {median_hint}."
            )
            values.append(np.nan)
            imputed_cols.append(feature)
            break

        values.append(val)
        break

input_data = pd.DataFrame([values], columns=features)

score = float(model.predict_proba(input_data)[0][1])
prediction = int(score >= threshold)

print("\n" + "=" * 54)
print("                 SCREENING RESULT")
print("=" * 54)

if prediction == 1:
    print(f"Result: Higher screening risk (score >= {threshold * 100:.0f}% cutoff)")
else:
    print(f"Result: Lower screening risk (score < {threshold * 100:.0f}% cutoff)")

print(f"Model risk score: ~{score * 100:.0f}% (uncalibrated; not a clinical probability)")
if imputed_cols:
    print(f"Imputed fields:   {', '.join(imputed_cols)}")

print("\nNote: Educational ML demonstration only; not a medical diagnosis.")
print("=" * 54)

