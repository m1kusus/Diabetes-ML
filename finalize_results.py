import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RepeatedStratifiedKFold,
    cross_validate,
    cross_val_predict,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    make_scorer,
)

os.makedirs("results", exist_ok=True)
os.makedirs("graphs", exist_ok=True)

TARGET_RECALL = 0.80
INVALID_COLS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# 1. Dataset audit
raw_df = pd.read_csv("dataset/diabetes_cleaned.csv")
dup_count = int(raw_df.duplicated().sum())
raw_rows = int(len(raw_df))

print("=== DATASET AUDIT ===")
print(f"Raw shape: {raw_df.shape}")
print(f"Duplicate rows: {dup_count}")
if dup_count > 0:
    print(
        "WARNING: Duplicates found! hyperparameter_tuning.py did not drop duplicates; "
        "add drop_duplicates() there and re-run it before trusting tuned pickles."
    )
    df = raw_df.drop_duplicates().reset_index(drop=True)
else:
    df = raw_df.copy()

zero_audit = {}
print("\nInvalid zero values (before imputation):")
for col in INVALID_COLS:
    cnt = int((df[col] == 0).sum())
    pct = 100.0 * cnt / len(df)
    zero_audit[col] = {"count": cnt, "percent": round(pct, 2)}
    print(f"  {col:15s}: {cnt:3d} / {len(df)} ({pct:.1f}%)")

class_counts = df["Outcome"].value_counts().sort_index().to_dict()
pos_rate = float(df["Outcome"].mean())
print(
    f"\nClass distribution: 0={class_counts.get(0, 0)}, "
    f"1={class_counts.get(1, 0)} (positive rate: {pos_rate * 100:.2f}%)"
)

df[INVALID_COLS] = df[INVALID_COLS].replace(0, np.nan)
X = df.drop("Outcome", axis=1)
y = df["Outcome"]
features = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(
    f"Split: X_train={len(X_train)} (pos={int(y_train.sum())}), "
    f"X_test={len(X_test)} (pos={int(y_test.sum())})"
)

# 2. Load baseline and tuned models
model_paths = {
    "Logistic Regression (Baseline)": "models/logistic_regression.pkl",
    "Decision Tree (Baseline)": "models/decision_tree.pkl",
    "Random Forest (Baseline)": "models/random_forest.pkl",
    "Logistic Regression (Tuned)": "models/logistic_regression_tuned.pkl",
    "Decision Tree (Tuned)": "models/decision_tree_tuned.pkl",
    "Random Forest (Tuned)": "models/random_forest_tuned.pkl",
}

for label, path in model_paths.items():
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Run model_training.py and hyperparameter_tuning.py first."
        )

all_models = {label: joblib.load(path) for label, path in model_paths.items()}
tuned_models = {
    "Logistic Regression": all_models["Logistic Regression (Tuned)"],
    "Decision Tree": all_models["Decision Tree (Tuned)"],
    "Random Forest": all_models["Random Forest (Tuned)"],
}
tuned_paths = {
    "Logistic Regression": model_paths["Logistic Regression (Tuned)"],
    "Decision Tree": model_paths["Decision Tree (Tuned)"],
    "Random Forest": model_paths["Random Forest (Tuned)"],
}

# 3. Repeated Stratified K-Fold CV on X_train ONLY
print("\n=== REPEATED STRATIFIED 5x3 CV ON X_TRAIN (THRESHOLD=0.50) ===")
print("Note: Tuned hyperparameters were picked on X_train; slight CV optimism should be disclosed.")

rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
scoring = {
    "roc_auc": "roc_auc",
    "avg_precision": "average_precision",
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "accuracy": "accuracy",
}

cv_rows = []
for label, model in all_models.items():
    cv_out = cross_validate(
        clone(model), X_train, y_train, cv=rskf, scoring=scoring, n_jobs=1
    )
    cv_rows.append({
        "Model": label,
        "ROC-AUC Mean": float(cv_out["test_roc_auc"].mean()),
        "ROC-AUC Std": float(cv_out["test_roc_auc"].std()),
        "PR-AUC Mean": float(cv_out["test_avg_precision"].mean()),
        "PR-AUC Std": float(cv_out["test_avg_precision"].std()),
        "Recall Mean": float(cv_out["test_recall"].mean()),
        "Recall Std": float(cv_out["test_recall"].std()),
        "Precision Mean": float(cv_out["test_precision"].mean()),
        "F1 Mean": float(cv_out["test_f1"].mean()),
        "Accuracy Mean": float(cv_out["test_accuracy"].mean()),
    })

cv_df = pd.DataFrame(cv_rows)
cv_df.to_csv("results/repeated_cv_summary.csv", index=False)
print(cv_df.round(4).to_string(index=False))

# 4. OOF threshold selection (X_train only) & test evaluation (tuned models)
print(f"\n=== OOF THRESHOLD TUNING (TARGET RECALL >= {TARGET_RECALL:.2f}) & TEST RESULTS ===")
oof_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
sns.set_theme(style="whitegrid")

threshold_rows = []
chosen_thresholds = {}
oof_stats = {}
test_probs = {}

for name, model in tuned_models.items():
    oof_probs = cross_val_predict(
        clone(model), X_train, y_train, cv=oof_cv, method="predict_proba", n_jobs=1
    )[:, 1]

    prec_oof, rec_oof, thr_oof = precision_recall_curve(y_train, oof_probs)
    valid_idx = np.where(rec_oof[:-1] >= TARGET_RECALL)[0]
    if len(valid_idx) > 0:
        best_idx = valid_idx[-1]
        thr = float(thr_oof[best_idx])
    else:
        thr = 0.0

    y_oof_pred = (oof_probs >= thr).astype(int)
    oof_rec = float(recall_score(y_train, y_oof_pred, zero_division=0))
    oof_prec = float(precision_score(y_train, y_oof_pred, zero_division=0))
    chosen_thresholds[name] = thr
    oof_stats[name] = {
        "threshold": round(thr, 4),
        "oof_recall": round(oof_rec, 4),
        "oof_precision": round(oof_prec, 4),
    }

    y_prob = model.predict_proba(X_test)[:, 1]
    test_probs[name] = y_prob

    y_pred_def = model.predict(X_test)
    y_pred_thr = (y_prob >= thr).astype(int)

    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))

    cm_def = confusion_matrix(y_test, y_pred_def, labels=[0, 1])
    cm_thr = confusion_matrix(y_test, y_pred_thr, labels=[0, 1])

    for op_label, y_p, cm, used_thr in [
        ("Default (0.50)", y_pred_def, cm_def, 0.50),
        (f"OOF Recall>={TARGET_RECALL:.2f}", y_pred_thr, cm_thr, thr),
    ]:
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        threshold_rows.append({
            "Model": name,
            "Operating Point": op_label,
            "Threshold": round(used_thr, 4),
            "Accuracy": float(accuracy_score(y_test, y_p)),
            "Precision": float(precision_score(y_test, y_p, zero_division=0)),
            "Recall": float(recall_score(y_test, y_p, zero_division=0)),
            "F1-score": float(f1_score(y_test, y_p, zero_division=0)),
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        })

    # Side-by-side confusion matrices for tuned model
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    tick_labels = ["Non-diabetic (0)", "Diabetic (1)"]

    sns.heatmap(
        cm_def, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=tick_labels, yticklabels=tick_labels, ax=axes[0],
    )
    axes[0].set_title(f"{name} (Tuned)\nDefault Threshold = 0.50")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    sns.heatmap(
        cm_thr, annot=True, fmt="d", cmap="Greens", cbar=False,
        xticklabels=tick_labels, yticklabels=tick_labels, ax=axes[1],
    )
    axes[1].set_title(f"{name} (Tuned)\nOOF Threshold = {thr:.3f} (target recall >= {TARGET_RECALL:.2f})")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    slug = name.lower().replace(" ", "_")
    plt.savefig(f"graphs/{slug}_tuned_confusion.png", dpi=150)
    plt.close()

thr_df = pd.DataFrame(threshold_rows)
thr_df.to_csv("results/tuned_threshold_evaluation.csv", index=False)
print(thr_df.round(4).to_string(index=False))

print("\nOOF Threshold Diagnostics (on X_train):")
for name, stats in oof_stats.items():
    print(
        f"  {name:20s}: thr={stats['threshold']:.4f} | "
        f"OOF Recall={stats['oof_recall']:.4f} | OOF Precision={stats['oof_precision']:.4f}"
    )

# 5. Combined ROC Curve (Tuned Models on X_test)
plt.figure(figsize=(7.5, 5.5))
for name, y_prob in test_probs.items():
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random (AUC = 0.500)")
plt.title("ROC Curves — Tuned Models (Test Set, n = 154)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("graphs/tuned_roc_curves.png", dpi=150)
plt.close()

# 6. Combined Precision-Recall Curve (Tuned Models on X_test)
plt.figure(figsize=(7.5, 5.5))
test_prev = float(y_test.mean())
for name, y_prob in test_probs.items():
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ap_val = average_precision_score(y_test, y_prob)
    line, = plt.plot(rec, prec, linewidth=2, label=f"{name} (AP = {ap_val:.3f})")

    # Mark the test operating point induced by the OOF-selected threshold
    y_p_thr = (y_prob >= chosen_thresholds[name]).astype(int)
    pt_rec = recall_score(y_test, y_p_thr, zero_division=0)
    pt_prec = precision_score(y_test, y_p_thr, zero_division=0)
    plt.scatter(
        [pt_rec], [pt_prec], color=line.get_color(), s=75, zorder=5,
        edgecolor="black", linewidth=0.8,
        label=f"{name} @ OOF thr={chosen_thresholds[name]:.2f}",
    )

plt.axhline(test_prev, linestyle="--", color="gray", label=f"Prevalence baseline ({test_prev:.2f})")
plt.title("Precision-Recall Curves — Tuned Models (Test Set)")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend(loc="lower left", fontsize=8.5)
plt.tight_layout()
plt.savefig("graphs/tuned_pr_curves.png", dpi=150)
plt.close()

# 7. Feature Importance Comparison (Tuned LR Standardized Coefficients vs Tuned RF Gini)
lr_coefs = tuned_models["Logistic Regression"].named_steps["classifier"].coef_[0]
rf_imps = tuned_models["Random Forest"].named_steps["classifier"].feature_importances_

lr_order = np.argsort(np.abs(lr_coefs))
rf_order = np.argsort(rf_imps)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

lr_colors = ["#1f4e79" if c >= 0 else "#a02d2d" for c in lr_coefs[lr_order]]
axes[0].barh([features[i] for i in lr_order], lr_coefs[lr_order], color=lr_colors)
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set_title("Tuned Logistic Regression\nStandardised Coefficients")
axes[0].set_xlabel("Coefficient (log-odds per 1 SD)")

axes[1].barh([features[i] for i in rf_order], rf_imps[rf_order], color="#236e4b")
axes[1].set_title("Tuned Random Forest\nGini Feature Importances")
axes[1].set_xlabel("Mean Decrease in Impurity")

plt.tight_layout()
plt.savefig("graphs/feature_importance_tuned.png", dpi=150)
plt.close()

# 8. BloodPressure Ablation (on X_train via RepeatedStratifiedKFold)
print("\n=== BLOOD PRESSURE ABLATION (REPEATED 5x3 CV ON X_TRAIN) ===")
ablation_rows = []
ablation_scoring = {
    "roc_auc": "roc_auc",
    "recall": make_scorer(recall_score, zero_division=0),
}
X_train_no_bp = X_train.drop(columns=["BloodPressure"])

for name, model in tuned_models.items():
    cv_full = cross_validate(
        clone(model), X_train, y_train, cv=rskf, scoring=ablation_scoring, n_jobs=1
    )
    cv_nobp = cross_validate(
        clone(model), X_train_no_bp, y_train, cv=rskf, scoring=ablation_scoring, n_jobs=1
    )
    auc_full = float(cv_full["test_roc_auc"].mean())
    auc_nobp = float(cv_nobp["test_roc_auc"].mean())
    rec_full = float(cv_full["test_recall"].mean())
    rec_nobp = float(cv_nobp["test_recall"].mean())
    ablation_rows.append({
        "Model": name,
        "AUC (8 features)": auc_full,
        "AUC (no BloodPressure)": auc_nobp,
        "Delta AUC (no BP - full)": auc_nobp - auc_full,
        "Recall (8 features)": rec_full,
        "Recall (no BloodPressure)": rec_nobp,
        "Delta Recall (no BP - full)": rec_nobp - rec_full,
    })

ablation_df = pd.DataFrame(ablation_rows)
ablation_df.to_csv("results/bloodpressure_ablation.csv", index=False)
print(ablation_df.round(4).to_string(index=False))

# 9. Select deployment model strictly from Repeated CV on X_train
tuned_cv_df = cv_df[cv_df["Model"].str.endswith("(Tuned)")].copy()
tuned_cv_df["BaseName"] = tuned_cv_df["Model"].str.replace(" (Tuned)", "", regex=False)
tuned_cv_df = tuned_cv_df.sort_values(
    by=["ROC-AUC Mean", "Recall Mean"], ascending=[False, False]
).reset_index(drop=True)

winner_row = tuned_cv_df.iloc[0]
winner_name = str(winner_row["BaseName"])
winner_model = tuned_models[winner_name]
winner_thr = float(chosen_thresholds[winner_name])

train_medians = dict(zip(
    features,
    [round(float(v), 2) for v in winner_model.named_steps["imputer"].statistics_],
))

deploy_config = {
    "model_name": winner_name,
    "model_path": tuned_paths[winner_name],
    "threshold": round(winner_thr, 4),
    "target_recall": TARGET_RECALL,
    "cv_roc_auc_mean": round(float(winner_row["ROC-AUC Mean"]), 4),
    "cv_roc_auc_std": round(float(winner_row["ROC-AUC Std"]), 4),
    "features": features,
    "invalid_zero_cols": INVALID_COLS,
    "train_medians": train_medians,
    "is_calibrated": False,
}

with open("models/deploy_config.json", "w") as f:
    json.dump(deploy_config, f, indent=2)

final_summary = {
    "dataset_audit": {
        "raw_rows": raw_rows,
        "duplicates": dup_count,
        "rows_used": int(len(df)),
        "class_0": int(class_counts.get(0, 0)),
        "class_1": int(class_counts.get(1, 0)),
        "positive_rate": round(pos_rate, 4),
        "train_rows": int(len(X_train)),
        "train_pos": int(y_train.sum()),
        "test_rows": int(len(X_test)),
        "test_pos": int(y_test.sum()),
        "invalid_zeros": zero_audit,
    },
    "deploy_selection": deploy_config,
    "oof_thresholds": oof_stats,
    "repeated_cv": cv_df.round(4).to_dict(orient="records"),
    "tuned_test_results": thr_df.round(4).to_dict(orient="records"),
    "bloodpressure_ablation": ablation_df.round(4).to_dict(orient="records"),
}

with open("results/final_summary.json", "w") as f:
    json.dump(final_summary, f, indent=2)

print("\n=== DEPLOYMENT MODEL SELECTED (VIA X_TRAIN REPEATED CV) ===")
print(
    f"Winner: {winner_name} | CV ROC-AUC: {deploy_config['cv_roc_auc_mean']:.4f} "
    f"(+/- {deploy_config['cv_roc_auc_std']:.4f}) | OOF Threshold: {deploy_config['threshold']:.4f}"
)
print("Saved: models/deploy_config.json, results/final_summary.json, and 5 new PNG plots in graphs/.")

