
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"


# ==========================================
# 2. Load Datasets
# ==========================================

student_assessment = pd.read_csv(
    DATA_PATH / "studentAssessment.csv"
)

assessments = pd.read_csv(
    DATA_PATH / "assessments.csv"
)

student_info = pd.read_csv(
    DATA_PATH / "studentInfo.csv"
)


# ==========================================
# 3. Convert Scores to Numeric
# ==========================================

student_assessment["score"] = pd.to_numeric(
    student_assessment["score"],
    errors="coerce"
)


# ==========================================
# 4. Attach Course Information
# ==========================================

assessment_data = student_assessment.merge(
    assessments[
        [
            "id_assessment",
            "code_module",
            "code_presentation"
        ]
    ],
    on="id_assessment",
    how="left"
)


# ==========================================
# 5. Calculate Scores per Registration
# ==========================================

student_scores = (
    assessment_data
    .groupby(
        [
            "id_student",
            "code_module",
            "code_presentation"
        ]
    )
    .agg(
        average_score=("score", "mean"),
        total_assessments=("score", "count")
    )
    .reset_index()
)


# ==========================================
# 6. Merge with Correct Student Registration
# ==========================================

df = student_info.merge(
    student_scores,
    on=[
        "id_student",
        "code_module",
        "code_presentation"
    ],
    how="left",
    validate="one_to_one"
)


# ==========================================
# 7. Outcome-wise Performance
# ==========================================

print("\n--- Assessment Performance by Final Outcome ---")

print(
    df.groupby("final_result")["average_score"]
    .agg(["count", "mean", "median"])
    .round(2)
)


# ==========================================
# 8. Visualisation
# ==========================================

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="final_result",
    y="average_score",
    order=["Distinction", "Pass", "Fail", "Withdrawn"]
)

plt.title("Assessment Performance by Final Student Outcome")
plt.xlabel("Final Result")
plt.ylabel("Average Assessment Score")

plt.tight_layout()
plt.show()
