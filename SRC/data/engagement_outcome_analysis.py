
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "Processed"


# ==========================================
# 2. Load Feature Dataset
# ==========================================

df = pd.read_csv(
    DATA_PATH / "student_engagement_features.csv"
)


# ==========================================
# 3. Engagement by Final Outcome
# ==========================================

summary = (
    df.groupby("final_result")
    .agg(
        registrations=("id_student", "count"),
        avg_total_clicks=("total_clicks", "mean"),
        avg_active_weeks=("active_weeks", "mean"),
        avg_inactive_weeks=("inactive_weeks", "mean"),
        avg_active_percentage=(
            "active_week_percentage", "mean"
        )
    )
    .round(2)
)

print("\n--- Engagement by Final Outcome ---")
print(summary)


# ==========================================
# 4. Visualise Average Total Clicks
# ==========================================

plt.figure(figsize=(9, 5))

sns.barplot(
    data=df,
    x="final_result",
    y="total_clicks",
    order=["Distinction", "Pass", "Fail", "Withdrawn"],
    estimator="mean"
)

plt.title("Average Total Clicks by Final Outcome")
plt.xlabel("Final Result")
plt.ylabel("Average Total Clicks")

plt.tight_layout()
plt.show()


# ==========================================
# 5. Visualise Active Week Percentage
# ==========================================

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="final_result",
    y="active_week_percentage",
    order=["Distinction", "Pass", "Fail", "Withdrawn"]
)

plt.title("Active Week Percentage by Final Outcome")
plt.xlabel("Final Result")
plt.ylabel("Active Weeks (%)")

plt.tight_layout()
plt.show()
