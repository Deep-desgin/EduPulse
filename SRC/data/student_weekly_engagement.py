
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"


# ==========================================
# 2. Load Datasets
# ==========================================

vle = pd.read_csv(DATA_PATH / "studentVle.csv")

student_info = pd.read_csv(
    DATA_PATH / "studentInfo.csv"
)


# ==========================================
# 3. Create Week Number
# ==========================================

# Week 1 represents days 0 to 6.
# Negative dates are kept separate.

vle["week"] = (vle["date"] // 7) + 1


# ==========================================
# 4. Aggregate Clicks per Registration
# ==========================================

weekly_data = (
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
# 5. Attach Student Outcomes
# ==========================================

weekly_data = weekly_data.merge(
    student_info[
        [
            "id_student",
            "code_module",
            "code_presentation",
            "final_result"
        ]
    ],
    on=[
        "id_student",
        "code_module",
        "code_presentation"
    ],
    how="left",
    validate="many_to_one"
)


# ==========================================
# 6. Average Weekly Engagement by Outcome
# ==========================================

outcome_weekly = (
    weekly_data[weekly_data["week"] >= 1]
    .groupby(["week", "final_result"])
    ["weekly_clicks"]
    .mean()
    .reset_index()
)

print("\n--- Weekly Engagement by Final Outcome ---")

print(
    outcome_weekly.head(20).to_string(index=False)
)


# ==========================================
# 7. Visualise Weekly Engagement
# ==========================================

plt.figure(figsize=(12, 6))

for outcome in [
    "Distinction",
    "Pass",
    "Fail",
    "Withdrawn"
]:

    group = outcome_weekly[
        outcome_weekly["final_result"] == outcome
    ]

    plt.plot(
        group["week"],
        group["weekly_clicks"],
        marker="o",
        label=outcome
    )

plt.title("Weekly VLE Engagement by Final Outcome")
plt.xlabel("Week")
plt.ylabel("Average Weekly Clicks")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()
