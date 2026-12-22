
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Create output directory
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load original cleaned dataset
df = pd.read_csv("dataset/diabetes_cleaned.csv")

# Replace invalid zero values with NaN
invalid_cols = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

df[invalid_cols] = df[invalid_cols].replace(0, np.nan)

# Separate features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Define model pipelines and parameter grids
models = {
    "Logistic Regression": {
        "pipeline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                random_state=42
            ))
        ]),
        "params": {
            "classifier__C": [0.01, 0.1, 1, 10, 100],
            "classifier__solver": ["lbfgs", "liblinear"]
        }
    },

    "Decision Tree": {
        "pipeline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(random_state=42))
        ]),
        "params": {
            "classifier__max_depth": [3, 5, 7, 10, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4]
        }
    },

    "Random Forest": {
        "pipeline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(random_state=42))
        ]),
        "params": {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [5, 10, 15, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4]
        }
    }
}

comparison = []

# Perform hyperparameter tuning
for name, config in models.items():

    print("\nTuning:", name)
    print("------------------------------")

    grid = GridSearchCV(
        estimator=config["pipeline"],
        param_grid=config["params"],
        cv=5,
        scoring="roc_auc",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    # Test set predictions
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    print("Best Parameters:", grid.best_params_)
    print("Best CV ROC-AUC:", round(grid.best_score_, 4))
    print("Test Accuracy:", round(accuracy, 4))
    print("Test Precision:", round(precision, 4))
    print("Test Recall:", round(recall, 4))
    print("Test F1-score:", round(f1, 4))
    print("Test ROC-AUC:", round(roc_auc, 4))

    # Save tuned model
    filename = name.lower().replace(" ", "_") + "_tuned.pkl"
    joblib.dump(best_model, "models/" + filename)

    comparison.append({
        "Model": name,
        "Best CV ROC-AUC": grid.best_score_,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": roc_auc,
        "Best Parameters": str(grid.best_params_)
    })

# Save comparison
results = pd.DataFrame(comparison)
results.to_csv("results/tuned_model_comparison.csv", index=False)

print("\nFINAL TUNED MODEL COMPARISON")
print(results.to_string(index=False))

print("\nTuning completed successfully!")
print("Results saved in results/tuned_model_comparison.csv")
