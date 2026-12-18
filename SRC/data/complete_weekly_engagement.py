
import pandas as pd
from pathlib import Path

# ==========================================
# 1. Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"
OUTPUT_PATH = PROJECT_ROOT / "data" / "Processed"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Load Datasets
# ==========================================

vle = pd.read_csv(DATA_PATH / "studentVle.csv")

student_info = pd.read_csv(
    DATA_PATH / "studentInfo.csv"
)


# ==========================================
# 3. Keep Course-period Activity
# ==========================================

vle = vle[vle["date"] >= 0].copy()

vle["week"] = (vle["date"] // 7) + 1


# ==========================================
# 4. Aggregate Weekly Clicks
# ==========================================

weekly_clicks = (
    vle.groupby(
        [
            "id_student",
            "code_module",
            "code_presentation",
            "week"
        ],
        as_index=False
    )
    .agg(
        weekly_clicks=("sum_click", "sum")
    )
)


# ==========================================
# 5. Find Maximum Week per Presentation
# ==========================================

presentation_weeks = (
    vle.groupby(
        ["code_module", "code_presentation"]
    )["week"]
    .max()
    .reset_index(name="max_week")
)


# ==========================================
# 6. Create Complete Registration-Week Grid
# ==========================================

registrations = student_info[
    [
        "id_student",
        "code_module",
        "code_presentation",
        "final_result"
    ]
].copy()

registrations = registrations.merge(
    presentation_weeks,
    on=["code_module", "code_presentation"],
    how="inner"
)

registrations["week"] = registrations["max_week"].apply(
    lambda x: list(range(1, int(x) + 1))
)

complete_data = registrations.explode("week")

complete_data["week"] = complete_data["week"].astype(int)


# ==========================================
# 7. Attach Weekly Clicks
# ==========================================

complete_data = complete_data.merge(
    weekly_clicks,
    on=[
        "id_student",
        "code_module",
        "code_presentation",
        "week"
    ],
    how="left",
    validate="one_to_one"
)

complete_data["weekly_clicks"] = (
    complete_data["weekly_clicks"].fillna(0)
)


# ==========================================
# 8. Average Engagement by Outcome
# ==========================================

outcome_weekly = (
    complete_data
    .groupby(["week", "final_result"])
    ["weekly_clicks"]
    .mean()
    .reset_index()
)

print("\n--- Complete Weekly Engagement by Outcome ---")

print(outcome_weekly.head(20).to_string(index=False))


# ==========================================
# 9. Save Processed Dataset
# ==========================================

complete_data.to_csv(
    OUTPUT_PATH / "complete_weekly_engagement.csv",
    index=False
)

outcome_weekly.to_csv(
    OUTPUT_PATH / "weekly_engagement_by_outcome.csv",
    index=False
)

print("\nProcessed files saved successfully.")
print("Total registration-week records:", len(complete_data))
print("Unique registrations:", complete_data[
    ["id_student", "code_module", "code_presentation"]
].drop_duplicates().shape[0])


# ==========================================
# 10. Validate Zero-Activity Records
# ==========================================

print(
    "\nZero-activity registration-weeks:",
    (complete_data["weekly_clicks"] == 0).sum()
)

