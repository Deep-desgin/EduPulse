
import pandas as pd
from pathlib import Path

# ==========================================
# 1. Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "Processed"

OUTPUT_PATH = DATA_PATH / "student_engagement_features.csv"


# ==========================================
# 2. Load Complete Weekly Dataset
# ==========================================

df = pd.read_csv(
    DATA_PATH / "complete_weekly_engagement.csv"
)


# ==========================================
# 3. Define Registration Identifiers
# ==========================================

registration_keys = [
    "id_student",
    "code_module",
    "code_presentation"
]


# ==========================================
# 4. Calculate Engagement Features
# ==========================================

features = (
    df.groupby(registration_keys)
    .agg(
        total_clicks=("weekly_clicks", "sum"),

        average_weekly_clicks=("weekly_clicks", "mean"),

        median_weekly_clicks=("weekly_clicks", "median"),

        active_weeks=(
            "weekly_clicks",
            lambda x: (x > 0).sum()
        ),

        inactive_weeks=(
            "weekly_clicks",
            lambda x: (x == 0).sum()
        ),

        maximum_weekly_clicks=("weekly_clicks", "max"),

        observed_weeks=("week", "nunique"),

        final_result=("final_result", "first")
    )
    .reset_index()
)


# ==========================================
# 5. Calculate Engagement Percentage
# ==========================================

features["active_week_percentage"] = (
    features["active_weeks"]
    / features["observed_weeks"]
    * 100
).round(2)


# ==========================================
# 6. Display Results
# ==========================================

print("\n--- Student Engagement Features ---")

print(features.head(10).to_string(index=False))


print("\n--- Feature Statistics ---")

print(
    features[
        [
            "total_clicks",
            "average_weekly_clicks",
            "active_weeks",
            "inactive_weeks",
            "active_week_percentage"
        ]
    ].describe().round(2)
)


# ==========================================
# 7. Save Processed Features
# ==========================================

features.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nFeature dataset saved successfully.")

print("Total registrations:", len(features))

print("Total features:", len(features.columns))
