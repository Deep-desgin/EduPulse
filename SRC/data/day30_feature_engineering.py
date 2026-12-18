
import pandas as pd
import numpy as np
import os

# ==========================================
# 1. LOAD DATASETS
# ==========================================

DATA_PATH = "data/Raw/"

student_info = pd.read_csv(
    DATA_PATH + "studentInfo.csv"
)

student_vle = pd.read_csv(
    DATA_PATH + "studentVle.csv"
)

student_assessment = pd.read_csv(
    DATA_PATH + "studentAssessment.csv"
)

assessments = pd.read_csv(
    DATA_PATH + "assessments.csv"
)

student_registration = pd.read_csv(
    DATA_PATH + "studentRegistration.csv"
)


# ==========================================
# 2. CONVERT COLUMNS TO NUMERIC
# ==========================================

date_columns = [
    "date_registration",
    "date_unregistration"
]

for column in date_columns:
    student_registration[column] = pd.to_numeric(
        student_registration[column],
        errors="coerce"
    )

student_assessment["date_submitted"] = pd.to_numeric(
    student_assessment["date_submitted"],
    errors="coerce"
)

student_assessment["score"] = pd.to_numeric(
    student_assessment["score"],
    errors="coerce"
)

assessments["date"] = pd.to_numeric(
    assessments["date"],
    errors="coerce"
)

student_vle["date"] = pd.to_numeric(
    student_vle["date"],
    errors="coerce"
)

student_vle["sum_click"] = pd.to_numeric(
    student_vle["sum_click"],
    errors="coerce"
)


# ==========================================
# 3. DEFINE STUDENT REGISTRATIONS
# ==========================================

registration = student_info[
    [
        "id_student",
        "code_module",
        "code_presentation",
        "final_result"
    ]
].merge(
    student_registration[
        [
            "id_student",
            "code_module",
            "code_presentation",
            "date_registration",
            "date_unregistration"
        ]
    ],
    on=[
        "id_student",
        "code_module",
        "code_presentation"
    ],
    how="left",
    validate="one_to_one"
)

print("\n--- ORIGINAL REGISTRATION DATA ---")
print("Total registrations:", len(registration))


# ==========================================
# 4. VLE ENGAGEMENT UP TO DAY 30
# ==========================================

vle_day30 = student_vle[
    (student_vle["date"] >= 0) &
    (student_vle["date"] <= 30)
].copy()

engagement_features = (
    vle_day30
    .groupby(
        [
            "id_student",
            "code_module",
            "code_presentation"
        ]
    )
    .agg(
        clicks_day_30=("sum_click", "sum"),
        active_days_30=("date", "nunique")
    )
    .reset_index()
)

registration = registration.merge(
    engagement_features,
    on=[
        "id_student",
        "code_module",
        "code_presentation"
    ],
    how="left",
    validate="one_to_one"
)

registration["clicks_day_30"] = (
    registration["clicks_day_30"].fillna(0)
)

registration["active_days_30"] = (
    registration["active_days_30"].fillna(0)
)


# ==========================================
# 5. CALCULATE OBSERVABLE DAYS
# ==========================================

# A student who registers after day 0
# should not automatically be assigned 31
# observable days.

registration["observable_days_30"] = (
    31 - registration["date_registration"].clip(lower=0, upper=30)
)

# If registration date is missing, use 31
# as a fallback and retain the missing date
# indicator for later quality checks.

registration["observable_days_30"] = (
    registration["observable_days_30"].fillna(31)
)

registration["inactive_days_30"] = (
    registration["observable_days_30"]
    - registration["active_days_30"]
).clip(lower=0)

registration["active_day_percentage_30"] = np.where(
    registration["observable_days_30"] > 0,
    (
        registration["active_days_30"]
        / registration["observable_days_30"]
    ) * 100,
    0
)


# ==========================================
# 6. ASSESSMENT FEATURES UP TO DAY 30
# ==========================================

assessment_details = student_assessment.merge(
    assessments[
        [
            "id_assessment",
            "code_module",
            "code_presentation",
            "date"
        ]
    ],
    on="id_assessment",
    how="inner",
    validate="many_to_one"
)

assessment_day30 = assessment_details[
    (assessment_details["date"] >= 0) &
    (assessment_details["date"] <= 30) &
    (assessment_details["date_submitted"] >= 0) &
    (assessment_details["date_submitted"] <= 30)
].copy()

assessment_features = (
    assessment_day30
    .groupby(
        [
            "id_student",
            "code_module",
            "code_presentation"
        ]
    )
    .agg(
        assessment_attempts_30=("id_assessment", "count"),
        average_score_30=("score", "mean")
    )
    .reset_index()
)

registration = registration.merge(
    assessment_features,
    on=[
        "id_student",
        "code_module",
        "code_presentation"
    ],
    how="left",
    validate="one_to_one"
)

registration["assessment_attempts_30"] = (
    registration["assessment_attempts_30"].fillna(0)
)


# ==========================================
# 7. CREATE WITHDRAWAL TARGET
# ==========================================

registration["withdrawn_by_day30"] = (
    registration["date_unregistration"].notna() &
    (registration["date_unregistration"] <= 30)
).astype(int)

registration["withdrawn_after_day30"] = (
    registration["date_unregistration"].notna() &
    (registration["date_unregistration"] > 30)
).astype(int)

print("\n--- WITHDRAWAL TARGET VALIDATION ---")

print(
    pd.crosstab(
        registration["final_result"],
        registration["withdrawn_after_day30"],
        margins=True
    )
)


# ==========================================
# 8. FILTER ELIGIBLE REGISTRATIONS
# ==========================================

# Keep registrations that had not withdrawn
# by day 30 and have a known final outcome.

eligible_mask = (
    (registration["withdrawn_by_day30"] == 0) &
    (registration["final_result"].notna())
)

model_data = registration[eligible_mask].copy()

# Target:
# 1 = Withdrawn after day 30
# 0 = Did not withdraw after day 30

model_data["target_withdrawal"] = (
    model_data["withdrawn_after_day30"]
)


# ==========================================
# 9. ELIGIBILITY VALIDATION
# ==========================================

print("\n--- ELIGIBILITY VALIDATION ---")

print(
    "Original registrations:",
    len(registration)
)

print(
    "Withdrawn by day 30:",
    registration["withdrawn_by_day30"].sum()
)

print(
    "Registrations not withdrawn by day 30:",
    (registration["withdrawn_by_day30"] == 0).sum()
)

print(
    "Missing final outcomes:",
    registration["final_result"].isna().sum()
)

print(
    "Eligible registrations:",
    eligible_mask.sum()
)

print(
    "Final model dataset:",
    len(model_data)
)

print(
    "Excluded registrations:",
    len(registration) - len(model_data)
)


# ==========================================
# 10. DATA QUALITY CHECKS
# ==========================================

print("\n--- DATA QUALITY REPORT ---")

print("\nMissing Values:")
print(model_data.isnull().sum())

print("\nDuplicate Registrations:")

print(
    model_data.duplicated(
        subset=[
            "id_student",
            "code_module",
            "code_presentation"
        ]
    ).sum()
)

print("\nNegative Feature Values:")

print(
    model_data[
        [
            "clicks_day_30",
            "active_days_30",
            "inactive_days_30",
            "assessment_attempts_30"
        ]
    ].lt(0).sum()
)


# ==========================================
# 11. TARGET DISTRIBUTION
# ==========================================

print("\n--- TARGET DISTRIBUTION ---")

print(
    model_data["target_withdrawal"].value_counts()
)

print("\nTarget Percentage:")

print(
    model_data["target_withdrawal"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ==========================================
# 12. SAVE FEATURE DATASET
# ==========================================

os.makedirs(
    "data/Processed",
    exist_ok=True
)

output_path = (
    "data/Processed/day30_student_features.csv"
)

model_data.to_csv(
    output_path,
    index=False
)


# ==========================================
# 13. DISPLAY FINAL RESULTS
# ==========================================

print("\n--- DAY-30 FEATURE DATASET ---")

print(model_data.head(10))

print("\nDataset Shape:")
print(model_data.shape)

print("\nFeature Columns:")
print(model_data.columns.tolist())

print("\nDataset Saved Successfully!")
print(output_path)
