
import pandas as pd
from pathlib import Path

# ==========================================
# 1. Load Datasets
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"

student_assessment = pd.read_csv(
    DATA_PATH / "studentAssessment.csv"
)

assessments = pd.read_csv(
    DATA_PATH / "assessments.csv"
)


# ==========================================
# 2. Convert Score to Numeric
# ==========================================

student_assessment["score"] = pd.to_numeric(
    student_assessment["score"],
    errors="coerce"
)

print("\n--- Score Data Type ---")
print(student_assessment["score"].dtype)


# ==========================================
# 3. Score Statistics
# ==========================================

print("\n--- Assessment Score Statistics ---")

print(
    student_assessment["score"].describe()
)


# ==========================================
# 4. Assessment Type Analysis
# ==========================================

assessment_summary = (
    student_assessment
    .merge(
        assessments[["id_assessment", "assessment_type"]],
        on="id_assessment",
        how="left"
    )
    .groupby("assessment_type")["score"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(2)
)

print("\n--- Performance by Assessment Type ---")
print(assessment_summary)


# ==========================================
# 5. Submission Status
# ==========================================

print("\n--- Banked Assessment Records ---")
print(
    student_assessment["is_banked"].value_counts()
)


# ==========================================
# 6. Duplicate Assessment Records
# ==========================================

print("\n--- Duplicate Assessment Records ---")

print(
    student_assessment.duplicated(
        subset=["id_assessment", "id_student"]
    ).sum()
)
