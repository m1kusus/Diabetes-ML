import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

INVALID_COLS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# Load cleaned dataset (raw zeros preserved for in-fold imputation)
df = pd.read_csv("dataset/diabetes_cleaned.csv")

dup_count = int(df.duplicated().sum())
print(f"Initial shape: {df.shape} | Duplicate rows: {dup_count}")
if dup_count > 0:
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Shape after dropping duplicates: {df.shape}")

df[INVALID_COLS] = df[INVALID_COLS].replace(0, np.nan)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"Training records: {len(X_train)} | Testing records: {len(X_test)}")

models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
    ]),
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(random_state=42)),
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    filename = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(model, os.path.join("models", filename))
    print(f"Trained and saved: models/{filename}")

# Show medians learned exclusively from X_train
lr_medians = dict(zip(
    X.columns,
    [round(float(v), 2) for v in models["Logistic Regression"].named_steps["imputer"].statistics_],
))
print("\nTraining-fold medians learned by SimpleImputer:")
for col in INVALID_COLS:
    print(f"  {col}: {lr_medians[col]}")

