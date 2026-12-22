
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create graphs directory
os.makedirs("graphs", exist_ok=True)

# Load preprocessed dataset
df = pd.read_csv("dataset/diabetes_preprocessed.csv")

sns.set_theme(style="whitegrid")

print("DATASET OVERVIEW")
print("----------------")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nStatistical Summary:")
print(df.describe())

# 1. Diabetes Outcome Distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Outcome")

plt.title("Diabetes Outcome Distribution")
plt.xlabel("Outcome (0 = Non-diabetic, 1 = Diabetic)")
plt.ylabel("Number of Patients")

plt.savefig("graphs/outcome_distribution.png")
plt.close()

# 2. Feature Distributions
df.hist(figsize=(14, 10), bins=20)

plt.suptitle("Distribution of Dataset Features")
plt.tight_layout()

plt.savefig("graphs/feature_distributions.png")
plt.close()

# 3. Correlation Heatmap
plt.figure(figsize=(11, 8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig("graphs/correlation_heatmap.png")
plt.close()

# 4. Glucose Comparison
plt.figure(figsize=(7, 5))

sns.boxplot(
    data=df,
    x="Outcome",
    y="Glucose"
)

plt.title("Glucose Levels by Diabetes Outcome")
plt.xlabel("Outcome")
plt.ylabel("Glucose Level")

plt.savefig("graphs/glucose_comparison.png")
plt.close()

# 5. BMI Comparison
plt.figure(figsize=(7, 5))

sns.boxplot(
    data=df,
    x="Outcome",
    y="BMI"
)

plt.title("BMI by Diabetes Outcome")
plt.xlabel("Outcome")
plt.ylabel("BMI")

plt.savefig("graphs/bmi_comparison.png")
plt.close()

# 6. Outlier Detection
features = df.drop(columns=["Outcome"]).columns

plt.figure(figsize=(14, 9))

for i, col in enumerate(features, 1):
    plt.subplot(2, 4, i)
    sns.boxplot(y=df[col])
    plt.title(col)

plt.tight_layout()
plt.savefig("graphs/outlier_detection.png")
plt.close()

# 7. Average Feature Values by Outcome
print("\nAVERAGE FEATURE VALUES BY OUTCOME")
print("---------------------------------")
print(df.groupby("Outcome").mean().round(2))

# 8. Correlation with Outcome
print("\nFEATURE CORRELATION WITH OUTCOME")
print("--------------------------------")
print(
    df.corr()["Outcome"]
      .drop("Outcome")
      .sort_values(ascending=False)
      .round(3)
)

print("\nEDA COMPLETED SUCCESSFULLY!")
print("All graphs saved in the graphs/ directory.")

