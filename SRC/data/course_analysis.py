
import pandas as pd
from pathlib import Path

# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"

df = pd.read_csv(DATA_PATH / "studentInfo.csv")


# ==========================================
# 1. Course-wise Student Registrations
# ==========================================

print("\n--- Course-wise Registrations ---")

course_counts = df["code_module"].value_counts().sort_index()
print(course_counts)


# ==========================================
# 2. Course-wise Final Outcomes
# ==========================================

print("\n--- Course-wise Final Outcomes ---")

course_outcomes = pd.crosstab(
    df["code_module"],
    df["final_result"]
)

print(course_outcomes)


# ==========================================
# 3. Course-wise Withdrawal Rate
# ==========================================

print("\n--- Course-wise Withdrawal Rate (%) ---")

withdrawal_rate = (
    df.assign(withdrawn=df["final_result"].eq("Withdrawn"))
    .groupby("code_module")["withdrawn"]
    .mean()
    .mul(100)
    .round(2)
)

print(withdrawal_rate.sort_values(ascending=False))
