
import pandas as pd
from pathlib import Path

# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"

df = pd.read_csv(DATA_PATH / "studentInfo.csv")


# 1. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())


# 2. Check student outcomes
print("\nStudent Final Results:")
print(df["final_result"].value_counts())


# 3. Calculate outcome percentages
print("\nOutcome Percentages:")
print(
    df["final_result"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# 4. Check unique course modules
print("\nCourse Modules:")
print(df["code_module"].unique())


# 5. Check presentation periods
print("\nPresentation Periods:")
print(df["code_presentation"].unique())


# ==========================================
# 6. Student Outcome Analysis
# ==========================================

outcomes = df["final_result"].value_counts()

print("\nStudent Outcome Counts:")
print(outcomes)

print("\nStudent Outcome Percentages:")
print(
    df["final_result"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# ==========================================
# 7. Course-wise Student Distribution
# ==========================================

print("\nStudents per Course Module:")
print(df["code_module"].value_counts().sort_index())

# ==========================================
# 8. Presentation-wise Distribution
# ==========================================

print("\nStudents per Presentation:")
print(df["code_presentation"].value_counts().sort_index())


import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 9. Student Outcome Visualisation
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="final_result",
    order=df["final_result"].value_counts().index
)

plt.title("Distribution of Student Final Results")
plt.xlabel("Final Result")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.show()


# ==========================================
# 10. Presentation-wise Distribution
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="code_presentation",
    order=["2013B", "2013J", "2014B", "2014J"]
)

plt.title("Student Registrations by Presentation")
plt.xlabel("Presentation Period")
plt.ylabel("Number of Registrations")

plt.tight_layout()
plt.show()
