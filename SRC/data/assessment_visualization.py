
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load datasets
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"

student_assessment = pd.read_csv(
    DATA_PATH / "studentAssessment.csv"
)

assessments = pd.read_csv(
    DATA_PATH / "assessments.csv"
)

# Convert scores to numeric
student_assessment["score"] = pd.to_numeric(
    student_assessment["score"],
    errors="coerce"
)

# Merge assessment types
df = student_assessment.merge(
    assessments[["id_assessment", "assessment_type"]],
    on="id_assessment",
    how="left"
)

# Remove only records with invalid scores for plotting
df = df.dropna(subset=["score", "assessment_type"])


# ==========================================
# 1. Overall Score Distribution
# ==========================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="score",
    bins=20,
    kde=True
)

plt.title("Distribution of Student Assessment Scores")
plt.xlabel("Score")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.show()


# ==========================================
# 2. Score Distribution by Assessment Type
# ==========================================

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="assessment_type",
    y="score"
)

plt.title("Assessment Scores by Assessment Type")
plt.xlabel("Assessment Type")
plt.ylabel("Score")

plt.tight_layout()
plt.show()
