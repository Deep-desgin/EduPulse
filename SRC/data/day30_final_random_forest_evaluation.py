
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "Processed"
MODEL_DIR = ROOT / "models"

# --------------------------------------------------
# 2. LOAD TEST DATA AND MODEL
# --------------------------------------------------

df = pd.read_csv(DATA / "day30_student_features.csv")

target = "target_withdrawal"

excluded = [
    "id_student",
    "date_unregistration",
    "final_result",
    "withdrawn_by_day30",
    "withdrawn_after_day30",
    target
]

X = df.drop(columns=excluded, errors="ignore").copy()
y = df[target].astype(int)

X["average_score_missing"] = X["average_score_30"].isna().astype(int)
X["date_registration_missing"] = X["date_registration"].isna().astype(int)

X = X.drop(columns=["date_registration"], errors="ignore")

test_mask = df["code_presentation"] == "2014J"

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

model = joblib.load(
    MODEL_DIR / "day30_random_forest_tuned.pkl"
)

# --------------------------------------------------
# 3. FINAL MODEL PREDICTIONS
# --------------------------------------------------

threshold = 0.50

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

# --------------------------------------------------
# 4. EVALUATION
# --------------------------------------------------

print("\n--- FINAL RANDOM FOREST RESULTS ---")

print("Test presentation: 2014J")
print("Test records:", len(X_test))
print("Threshold:", threshold)

print("Accuracy:",
      round(accuracy_score(y_test, predictions), 4))

print("Precision:",
      round(precision_score(y_test, predictions, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_test, predictions, zero_division=0), 4))

print("F1 Score:",
      round(f1_score(y_test, predictions, zero_division=0), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_test, probabilities), 4))

print("PR-AUC:",
      round(average_precision_score(y_test, probabilities), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["No Withdrawal", "Withdrawal"],
    zero_division=0
))

# --------------------------------------------------
# 5. SAVE PREDICTIONS
# --------------------------------------------------

prediction_results = pd.DataFrame({
    "actual_withdrawal": y_test.to_numpy(),
    "predicted_withdrawal": predictions,
    "withdrawal_probability": probabilities
})

prediction_results.to_csv(
    DATA / "day30_final_predictions.csv",
    index=False
)

print("\nFinal predictions saved successfully.")
print("day30_final_predictions.csv")
