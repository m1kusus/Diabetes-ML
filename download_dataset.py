import pandas as pd

file_path = "dataset/pima-indians-diabetes.csv"

columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

df = pd.read_csv(file_path, header=None, names=columns)

print("Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst Five Records:")
print(df.head())

print("\nTarget Distribution:")
print(df["Outcome"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum())

# Save cleaned dataset with proper column names
df.to_csv("dataset/diabetes_cleaned.csv", index=False)

print("\nClean dataset saved successfully!")
