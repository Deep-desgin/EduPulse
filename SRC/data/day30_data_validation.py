
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT /
    "data" /
    "Processed" /
    "day30_student_features.csv"
)

df = pd.read_csv(DATA_PATH)


# ==========================================
# 2. DEFINE PREDICTIVE FEATURES
# ==========================================

feature_columns = [
    "clicks_day_30",
    "active_days_30",
    "observable_days_30",
    "inactive_days_30",
    "active_day_percentage_30",
    "assessment_attempts_30",
    "average_score_30"
]

target_column = "target_withdrawal"


# ==========================================
# 3. FEATURE STATISTICS
# ==========================================

print("\n--- FEATURE STATISTICS ---")

print(
    df[feature_columns]
    .describe()
    .round(2)
)


# ==========================================
# 4. MISSING VALUE ANALYSIS
# ==========================================

print("\n--- FEATURE MISSING VALUES ---")

missing = df[feature_columns].isnull().sum()

missing_percentage = (
    missing / len(df) * 100
).round(2)

missing_report = pd.DataFrame({
    "Missing Values": missing,
    "Missing Percentage": missing_percentage
})

print(missing_report)


# ==========================================
# 5. TARGET-WISE FEATURE COMPARISON
# ==========================================

print("\n--- FEATURES BY WITHDRAWAL TARGET ---")

print(
    df.groupby(target_column)[feature_columns]
    .mean()
    .round(2)
)


# ==========================================
# 6. TARGET DISTRIBUTION
# ==========================================

print("\n--- TARGET DISTRIBUTION ---")

print(df[target_column].value_counts())

print(
    df[target_column]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ==========================================
# 7. LEAKAGE COLUMN CHECK
# ==========================================

excluded_columns = [
    "id_student",
    "date_unregistration",
    "final_result",
    "withdrawn_by_day30",
    "withdrawn_after_day30"
]

print("\n--- EXCLUDED LEAKAGE COLUMNS ---")

print(excluded_columns)


# ==========================================
# 8. FINAL VALIDATION
# ==========================================

print("\n--- VALIDATION SUMMARY ---")

print("Total records:", len(df))

print("Total features:", len(feature_columns))

print("Target missing values:", df[target_column].isnull().sum())

print(
    "Duplicate registrations:",
    df.duplicated(
        subset=[
            "id_student",
            "code_module",
            "code_presentation"
        ]
    ).sum()
)

print("\nValidation completed.")
