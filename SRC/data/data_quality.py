
import pandas as pd
from pathlib import Path

# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"

df = pd.read_csv(DATA_PATH / "studentInfo.csv")


# ==========================================
# 1. Duplicate Records
# ==========================================

print("\n--- Duplicate Records ---")
print(df.duplicated().sum())


# ==========================================
# 2. Missing Values
# ==========================================

print("\n--- Missing Values ---")
print(df.isnull().sum())


# ==========================================
# 3. Unique Values
# ==========================================

print("\n--- Unique Values in Each Column ---")
for column in df.columns:
    print(f"{column}: {df[column].nunique()}")


# ==========================================
# 4. Final Result Validation
# ==========================================

print("\n--- Final Result Categories ---")
print(df["final_result"].unique())


# ==========================================
# 5. Student ID Validation
# ==========================================

print("\n--- Student ID Check ---")
print("Unique student IDs:", df["id_student"].nunique())
print("Total records:", len(df))


# ==========================================
# 6. Data Quality Summary
# ==========================================

print("\n--- Data Quality Summary ---")
print("Total rows:", df.shape[0])
print("Total columns:", df.shape[1])
print("Duplicate rows:", df.duplicated().sum())
print("Total missing values:", df.isnull().sum().sum())

