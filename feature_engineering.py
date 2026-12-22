
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.feature_selection import mutual_info_classif

# Create output directories
os.makedirs("results", exist_ok=True)
os.makedirs("graphs", exist_ok=True)

# Load preprocessed dataset
df = pd.read_csv("dataset/diabetes_preprocessed.csv")

# Separate independent and dependent variables
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

print("FEATURE AND TARGET SEPARATION")
print("--------------------------------")
print("Input features:", X.shape)
print("Target variable:", y.shape)
print("\nFeatures:")
print(X.columns.tolist())

# 1. Correlation-based feature analysis
correlation = df.corr()["Outcome"].drop("Outcome")

correlation_ranking = correlation.abs().sort_values(
    ascending=False
)

print("\nCORRELATION RANKING")
print(correlation_ranking.round(3))

# 2. Mutual Information analysis
mi_scores = mutual_info_classif(
    X,
    y,
    random_state=42
)

mi_ranking = pd.Series(
    mi_scores,
    index=X.columns
).sort_values(ascending=False)

print("\nMUTUAL INFORMATION RANKING")
print(mi_ranking.round(3))

# 3. Combine feature rankings
feature_ranking = pd.DataFrame({
    "Correlation": correlation,
    "Absolute_Correlation": correlation.abs(),
    "Mutual_Information": mi_ranking
})

feature_ranking = feature_ranking.sort_values(
    by="Absolute_Correlation",
    ascending=False
)

print("\nFINAL FEATURE RANKING")
print(feature_ranking.round(3))

# Save ranking
feature_ranking.to_csv(
    "results/feature_ranking.csv"
)

# 4. Visualize correlation ranking
plt.figure(figsize=(9, 5))

sns.barplot(
    x=correlation_ranking.values,
    y=correlation_ranking.index
)

plt.title("Feature Correlation with Diabetes Outcome")
plt.xlabel("Absolute Correlation")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig("graphs/feature_correlation.png")
plt.close()

# 5. Visualize mutual information
plt.figure(figsize=(9, 5))

sns.barplot(
    x=mi_ranking.values,
    y=mi_ranking.index
)

plt.title("Mutual Information Feature Importance")
plt.xlabel("Mutual Information Score")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig("graphs/mutual_information.png")
plt.close()

# 6. Retain all eight features
selected_features = X.columns.tolist()

print("\nSELECTED FEATURES")
print(selected_features)

print("\nTotal selected features:", len(selected_features))

print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
