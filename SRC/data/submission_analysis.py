
import pandas as pd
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
# 3. Merge Assessment Deadlines
# ==========================================

assessment_data = student_assessment.merge(
    assessments[
        ["id_assessment", "date", "code_module",
         "code_presentation"]
    ],
    on="id_assessment",
    how="left"
)


# ==========================================
# 4. Calculate Submission Behaviour
# ==========================================

# Convert submission dates and deadlines to numeric
assessment_data["date_submitted"] = pd.to_numeric(
    assessment_data["date_submitted"],
    errors="coerce"
)

assessment_data["date"] = pd.to_numeric(
    assessment_data["date"],
    errors="coerce"
)

# Calculate submission delay
assessment_data["days_difference"] = (
    assessment_data["date_submitted"]
    - assessment_data["date"]
)

# Classify submission status
assessment_data["submission_status"] = "On Time"

assessment_data.loc[
    assessment_data["days_difference"] > 0,
    "submission_status"
] = "Late"

assessment_data.loc[
    assessment_data["days_difference"].isna(),
    "submission_status"
] = "Unknown"

assessment_data["submission_status"] = (
    assessment_data["days_difference"]
    .apply(
        lambda x:
        "Late" if x > 0
        else "On Time"
    )
)


# ==========================================
# 5. Submission Summary
# ==========================================

print("\n--- Submission Status ---")

print(
    assessment_data["submission_status"]
    .value_counts()
)


# ==========================================
# 6. Submission Behaviour by Outcome
# ==========================================

registration_submissions = (
    assessment_data
    .groupby(
        [
            "id_student",
            "code_module",
            "code_presentation"
        ]
    )
    .agg(
        total_submissions=("id_assessment", "count"),
        late_submissions=("submission_status",
                           lambda x: (x == "Late").sum())
    )
    .reset_index()
)

registration_submissions = student_info.merge(
    registration_submissions,
    on=[
        "id_student",
        "code_module",
        "code_presentation"
    ],
    how="left",
    validate="one_to_one"
)

print("\n--- Submission Behaviour by Final Outcome ---")

print(
    registration_submissions
    .groupby("final_result")
    .agg(
        registrations=("id_student", "count"),
        avg_submissions=("total_submissions", "mean"),
        avg_late_submissions=("late_submissions", "mean")
    )
    .round(2)
)
