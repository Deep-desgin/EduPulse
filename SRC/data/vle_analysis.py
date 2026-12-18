
import pandas as pd
from pathlib import Path

# ==========================================
# 1. Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"


# ==========================================
# 2. Load VLE Dataset
# ==========================================

vle = pd.read_csv(DATA_PATH / "studentVle.csv")

student_info = pd.read_csv(
    DATA_PATH / "studentInfo.csv"
)


# ==========================================
# 3. Dataset Overview
# ==========================================

print("\n--- VLE Dataset Overview ---")

print(vle.head())
print("\nShape:", vle.shape)

print("\nMissing Values:")
print(vle.isnull().sum())


# ==========================================
# 4. Total Student Clicks
# ==========================================

print("\n--- Total VLE Clicks ---")

print(vle["sum_click"].sum())


# ==========================================
# 5. Clicks per Student Registration
# ==========================================

student_clicks = (
    vle.groupby(
        [
            "id_student",
            "code_module",
            "code_presentation"
        ]
    )
    .agg(
        total_clicks=("sum_click", "sum"),
        active_days=("date", "nunique")
    )
    .reset_index()
)


# ==========================================
# 6. Merge with Student Outcomes
# ==========================================

engagement = student_info.merge(
    student_clicks,
    on=[
        "id_student",
        "code_module",
        "code_presentation"
    ],
    how="left",
    validate="one_to_one"
)

engagement["total_clicks"] = (
    engagement["total_clicks"].fillna(0)
)

engagement["active_days"] = (
    engagement["active_days"].fillna(0)
)


# ==========================================
# 7. Engagement by Final Outcome
# ==========================================

print("\n--- Engagement by Final Outcome ---")

print(
    engagement.groupby("final_result")
    .agg(
        registrations=("id_student", "count"),
        avg_clicks=("total_clicks", "mean"),
        median_clicks=("total_clicks", "median"),
        avg_active_days=("active_days", "mean")
    )
    .round(2)
)
