
import pandas as pd
from pathlib import Path

# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"

df = pd.read_csv(DATA_PATH / "studentInfo.csv")


# ==========================================
# 1. Presentation-wise Registrations
# ==========================================

print("\n--- Registrations by Presentation ---")

print(
    df["code_presentation"]
    .value_counts()
    .sort_index()
)


# ==========================================
# 2. Presentation-wise Final Outcomes
# ==========================================

print("\n--- Outcomes by Presentation ---")

outcomes = pd.crosstab(
    df["code_presentation"],
    df["final_result"]
)

print(outcomes)


# ==========================================
# 3. Presentation-wise Withdrawal Rate
# ==========================================

print("\n--- Withdrawal Rate by Presentation (%) ---")

withdrawal_rate = (
    df.assign(
        withdrawn=df["final_result"].eq("Withdrawn")
    )
    .groupby("code_presentation")["withdrawn"]
    .mean()
    .mul(100)
    .round(2)
)

print(withdrawal_rate)

