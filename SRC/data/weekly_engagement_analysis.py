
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
# 3. Create Weekly Engagement
# ==========================================

vle["week"] = (vle["date"] // 7) + 1

weekly_engagement = (
    vle.groupby("week")["sum_click"]
    .sum()
    .reset_index()
)


# ==========================================
# 4. Display Weekly Clicks
# ==========================================

print("\n--- Weekly VLE Engagement ---")
print(weekly_engagement.to_string(index=False))


# ==========================================
# 5. Weekly Engagement Visualisation
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    weekly_engagement["week"],
    weekly_engagement["sum_click"],
    marker="o"
)

plt.title("Weekly Student VLE Engagement")
plt.xlabel("Week")
plt.ylabel("Total Clicks")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
