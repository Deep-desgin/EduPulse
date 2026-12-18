
import pandas as pd
from pathlib import Path

# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"

df = pd.read_csv(DATA_PATH / "studentInfo.csv")


# ==========================================
# 1. Course-wise Withdrawal Rate
#    Across Each Presentation
# ==========================================

df["withdrawn"] = df["final_result"].eq("Withdrawn")

withdrawal_analysis = (
    df.groupby(["code_module", "code_presentation"])
    .agg(
        registrations=("id_student", "count"),
        withdrawals=("withdrawn", "sum"),
        withdrawal_rate=("withdrawn", "mean")
    )
    .reset_index()
)

withdrawal_analysis["withdrawal_rate"] = (
    withdrawal_analysis["withdrawal_rate"] * 100
).round(2)


# ==========================================
# 2. Display Results
# ==========================================

print("\n--- Course and Presentation Analysis ---")

print(
    withdrawal_analysis.sort_values(
        ["code_module", "code_presentation"]
    ).to_string(index=False)
)


# ==========================================
# 3. Highest Withdrawal Rate
# ==========================================

print("\n--- Highest Withdrawal Rate ---")

print(
    withdrawal_analysis.loc[
        withdrawal_analysis["withdrawal_rate"].idxmax()
    ]
)


# ==========================================
# 4. Lowest Withdrawal Rate
# ==========================================

print("\n--- Lowest Withdrawal Rate ---")

print(
    withdrawal_analysis.loc[
        withdrawal_analysis["withdrawal_rate"].idxmin()
    ]
)

