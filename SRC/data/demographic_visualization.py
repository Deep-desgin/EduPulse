
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"

df = pd.read_csv(DATA_PATH / "studentInfo.csv")

# Create withdrawal indicator
df["withdrawn"] = df["final_result"].eq("Withdrawn")


# ==========================================
# 1. Gender-wise Withdrawal Rate
# ==========================================

gender_data = (
    df.groupby("gender")["withdrawn"]
    .mean()
    .mul(100)
)

plt.figure(figsize=(7, 5))
sns.barplot(x=gender_data.index, y=gender_data.values)

plt.title("Withdrawal Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Withdrawal Rate (%)")
plt.tight_layout()
plt.show()


# ==========================================
# 2. Age-wise Withdrawal Rate
# ==========================================

age_data = (
    df.groupby("age_band")["withdrawn"]
    .mean()
    .mul(100)
)

plt.figure(figsize=(7, 5))
sns.barplot(x=age_data.index, y=age_data.values)

plt.title("Withdrawal Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Withdrawal Rate (%)")
plt.tight_layout()
plt.show()


# ==========================================
# 3. Education-wise Withdrawal Rate
# ==========================================

education_data = (
    df.groupby("highest_education")["withdrawn"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 5))
sns.barplot(
    x=education_data.values,
    y=education_data.index
)

plt.title("Withdrawal Rate by Education Level")
plt.xlabel("Withdrawal Rate (%)")
plt.ylabel("Education Level")
plt.tight_layout()
plt.show()


# ==========================================
# 4. Disability-wise Withdrawal Rate
# ==========================================

disability_data = (
    df.groupby("disability")["withdrawn"]
    .mean()
    .mul(100)
)

plt.figure(figsize=(7, 5))
sns.barplot(
    x=disability_data.index,
    y=disability_data.values
)

plt.title("Withdrawal Rate by Disability Indicator")
plt.xlabel("Disability Indicator")
plt.ylabel("Withdrawal Rate (%)")
plt.tight_layout()
plt.show()

