
import pandas as pd
from pathlib import Path

# ==========================================
# 1. Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"


# ==========================================
# 2. Load Assessment Datasets
# ==========================================

student_assessment = pd.read_csv(
    DATA_PATH / "studentAssessment.csv"
)

assessments = pd.read_csv(
    DATA_PATH / "assessments.csv"
)


# ==========================================
# 3. Student Assessment Overview
# ==========================================

print("\n--- Student Assessment Dataset ---")

print(student_assessment.head())
print("\nShape:", student_assessment.shape)
print("\nMissing Values:")
print(student_assessment.isnull().sum())


# ==========================================
# 4. Assessment Information
# ==========================================

print("\n--- Assessment Details ---")

print(assessments.head())
print("\nShape:", assessments.shape)
print("\nMissing Values:")
print(assessments.isnull().sum())


# ==========================================
# 5. Assessment Score Summary
# ==========================================

print("\n--- Assessment Score Statistics ---")

print(
    student_assessment["score"].describe()
)


# ==========================================
# 6. Assessment Type Distribution
# ==========================================

print("\n--- Assessment Type Distribution ---")

print(
    assessments["assessment_type"].value_counts()
)
