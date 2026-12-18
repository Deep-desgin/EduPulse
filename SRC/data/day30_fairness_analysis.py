
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "Processed"
OUTPUT = ROOT / "reports" / "fairness"

OUTPUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. CONFIDENCE INTERVAL FUNCTION
# --------------------------------------------------

def wilson_ci(successes, total, z=1.96):

    if total == 0:
        return np.nan, np.nan

    p = successes / total

    denominator = 1 + (z ** 2 / total)

    centre = (
        p + (z ** 2 / (2 * total))
    ) / denominator

    margin = (
        z * np.sqrt(
            (p * (1 - p) / total)
            + (z ** 2 / (4 * total ** 2))
        )
    ) / denominator

    return centre - margin, centre + margin


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

students = pd.read_csv(
    ROOT / "data" / "Raw" / "studentInfo.csv"
)

features = pd.read_csv(
    DATA / "day30_student_features.csv"
)

predictions = pd.read_csv(
    DATA / "day30_final_predictions.csv"
)

# --------------------------------------------------
# 4. IDENTIFY TEST COHORT
# --------------------------------------------------

test_students = features[
    features["code_presentation"] == "2014J"
].copy()

test_students = test_students.reset_index(drop=True)

# Check prediction alignment
if len(test_students) != len(predictions):
    raise ValueError(
        "Prediction and test dataset sizes do not match."
    )

if not np.array_equal(
    test_students["target_withdrawal"].to_numpy(),
    predictions["actual_withdrawal"].to_numpy()
):
    raise ValueError(
        "Prediction rows do not match test records."
    )

# Attach predictions
test_students["actual"] = predictions[
    "actual_withdrawal"
].to_numpy()

test_students["predicted"] = predictions[
    "predicted_withdrawal"
].to_numpy()

# --------------------------------------------------
# 5. CORRECT DEMOGRAPHIC MERGE
# --------------------------------------------------

registration_keys = [
    "id_student",
    "code_module",
    "code_presentation"
]

demographic_columns = [
    "gender",
    "age_band",
    "highest_education",
    "disability"
]

student_info = students[
    registration_keys + demographic_columns
].copy()

# Check duplicate registration keys
if student_info.duplicated(registration_keys).any():
    raise ValueError(
        "Duplicate registration keys found in studentInfo.csv."
    )

# Merge using all three keys
test_students = test_students.merge(
    student_info,
    on=registration_keys,
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\nDemographic merge results:")
print(test_students["_merge"].value_counts())

if not (test_students["_merge"] == "both").all():
    raise ValueError(
        "Some test registrations did not match demographic data."
    )

test_students.drop(columns=["_merge"], inplace=True)

print("\nCorrect demographic merge completed.")

# --------------------------------------------------
# 6. FAIRNESS METRICS
# --------------------------------------------------

protected_groups = [
    "gender",
    "age_band",
    "highest_education",
    "disability"
]

all_results = []

for column in protected_groups:

    print(f"\n========== {column.upper()} ==========")

    results = []

    for group, subset in test_students.groupby(
        column,
        dropna=False
    ):

        actual = subset["actual"]
        predicted = subset["predicted"]

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        ).ravel()

        # Recall confidence interval
        recall_lower, recall_upper = wilson_ci(
            tp, tp + fn
        )

        # Precision confidence interval
        precision_lower, precision_upper = wilson_ci(
            tp, tp + fp
        )

        # False positive rate confidence interval
        fpr_lower, fpr_upper = wilson_ci(
            fp, fp + tn
        )

        # Selection rate confidence interval
        selection_lower, selection_upper = wilson_ci(
            predicted.sum(), len(subset)
        )

        # Metrics
        result = {

            "attribute": column,
            "group": str(group),
            "sample_size": len(subset),

            "withdrawal_rate": actual.mean(),
            "selection_rate": predicted.mean(),

            "accuracy": accuracy_score(
                actual, predicted
            ),

            "precision": precision_score(
                actual,
                predicted,
                zero_division=0
            ),

            "recall": recall_score(
                actual,
                predicted,
                zero_division=0
            ),

            "f1_score": f1_score(
                actual,
                predicted,
                zero_division=0
            ),

            "false_positive_rate": (
                fp / (fp + tn)
                if (fp + tn) > 0 else 0
            ),

            "false_negative_rate": (
                fn / (fn + tp)
                if (fn + tp) > 0 else 0
            ),

            "recall_ci_lower": recall_lower,
            "recall_ci_upper": recall_upper,

            "precision_ci_lower": precision_lower,
            "precision_ci_upper": precision_upper,

            "fpr_ci_lower": fpr_lower,
            "fpr_ci_upper": fpr_upper,

            "selection_ci_lower": selection_lower,
            "selection_ci_upper": selection_upper
        }

        results.append(result)
        all_results.append(result)

    group_df = pd.DataFrame(results)

    print(group_df.to_string(index=False))


# --------------------------------------------------
# 7. SAVE FAIRNESS RESULTS
# --------------------------------------------------

fairness_df = pd.DataFrame(all_results)

csv_path = OUTPUT / "day30_fairness_metrics.csv"

fairness_df.to_csv(
    csv_path,
    index=False
)

# --------------------------------------------------
# 8. RECALL COMPARISON PLOTS
# --------------------------------------------------

for attribute in protected_groups:

    subset = fairness_df[
        fairness_df["attribute"] == attribute
    ]

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=subset,
        x="group",
        y="recall"
    )

    plt.title(
        f"Withdrawal Recall by {attribute}"
    )

    plt.xlabel(attribute)
    plt.ylabel("Recall")

    plt.xticks(
        rotation=30,
        ha="right"
    )

    plt.ylim(0, 1)

    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"recall_by_{attribute}.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 9. COMPLETION
# --------------------------------------------------

print("\n===================================")
print("FAIRNESS ANALYSIS COMPLETED")
print("===================================")

print("\nTotal test registrations:", len(test_students))

print("\nSaved files:")
print(csv_path)

print("\nSaved charts:")
for attribute in protected_groups:
    print(OUTPUT / f"recall_by_{attribute}.png")
