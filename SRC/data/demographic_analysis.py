
import pandas as pd
from pathlib import Path

# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"

df = pd.read_csv(DATA_PATH / "studentInfo.csv")


# ==========================================
# 1. Gender-wise Withdrawal Analysis
# ==========================================

print("\n--- Gender-wise Withdrawal Rate ---")

print(
    df.assign(withdrawn=df["final_result"].eq("Withdrawn"))
    .groupby("gender")["withdrawn"]
    .agg(["count", "sum", "mean"])
)


# ==========================================
# 2. Age-wise Withdrawal Analysis
# ==========================================

print("\n--- Age-wise Withdrawal Rate ---")

print(
    df.assign(withdrawn=df["final_result"].eq("Withdrawn"))
    .groupby("age_band")["withdrawn"]
    .agg(["count", "sum", "mean"])
)


# ==========================================
# 3. Education-wise Withdrawal Analysis
# ==========================================

print("\n--- Education-wise Withdrawal Rate ---")

print(
    df.assign(withdrawn=df["final_result"].eq("Withdrawn"))
    .groupby("highest_education")["withdrawn"]
    .agg(["count", "sum", "mean"])
)


# ==========================================
# 4. Disability-wise Withdrawal Analysis
# ==========================================

print("\n--- Disability-wise Withdrawal Rate ---")

print(
    df.assign(withdrawn=df["final_result"].eq("Withdrawn"))
    .groupby("disability")["withdrawn"]
    .agg(["count", "sum", "mean"])
)


# ==========================================
# 5. Previous Attempts Analysis
# ==========================================

print("\n--- Previous Attempts vs Withdrawal ---")

print(
    df.assign(withdrawn=df["final_result"].eq("Withdrawn"))
    .groupby("num_of_prev_attempts")["withdrawn"]
    .agg(["count", "sum", "mean"])
)

