
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/diabetes_cleaned.csv")

print("INITIAL DATASET")
print("Shape:", df.shape)

# 1. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 2. Check duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# Remove duplicates if present
df = df.drop_duplicates()

# 3. Check data types
print("\nData Types:")
print(df.dtypes)

# 4. Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# 5. Check invalid zero values
columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

print("\nInvalid Zero Values:")
for col in columns:
    print(col, ":", (df[col] == 0).sum())

# 6. Replace invalid zeros with missing values
for col in columns:
    df[col] = df[col].replace(0, pd.NA)

# 7. Impute missing values using median
for col in columns:
    df[col] = df[col].fillna(df[col].median())

# 8. Verify after preprocessing
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# 9. Save preprocessed dataset
df.to_csv("dataset/diabetes_preprocessed.csv", index=False)

print("\nPreprocessed dataset saved successfully!")
print("Final Shape:", df.shape)
