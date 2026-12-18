
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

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

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "Processed"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "day30_train_processed.csv"
TEST_PATH = DATA_DIR / "day30_test_processed.csv"

# --------------------------------------------------
# 2. LOAD PROCESSED DATA
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

target = "target_withdrawal"

X_train = train_df.drop(columns=[target])
y_train = train_df[target]

X_test = test_df.drop(columns=[target])
y_test = test_df[target]

print("\n--- DATASET INFORMATION ---")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# Ensure train and test feature columns match.
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing feature columns do not match.")

# --------------------------------------------------
# 3. TRAIN DUMMY BASELINE
# --------------------------------------------------

dummy_model = DummyClassifier(strategy="most_frequent")
dummy_model.fit(X_train, y_train)

dummy_predictions = dummy_model.predict(X_test)

# --------------------------------------------------
# 4. TRAIN LOGISTIC REGRESSION
# --------------------------------------------------

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# --------------------------------------------------
# 5. PREDICTIONS
# --------------------------------------------------

y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 6. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(name, actual, predicted, probability=None):

    print(f"\n--- {name} ---")

    print("Accuracy:",
          round(accuracy_score(actual, predicted), 4))

    print("Precision:",
          round(precision_score(actual, predicted, zero_division=0), 4))

    print("Recall:",
          round(recall_score(actual, predicted, zero_division=0), 4))

    print("F1 Score:",
          round(f1_score(actual, predicted, zero_division=0), 4))

    if probability is not None:
        print("ROC-AUC:",
              round(roc_auc_score(actual, probability), 4))

        print("PR-AUC:",
              round(average_precision_score(actual, probability), 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(actual, predicted))

    print("\nClassification Report:")
    print(classification_report(
        actual,
        predicted,
        target_names=["No Withdrawal", "Withdrawal"],
        zero_division=0
    ))

# --------------------------------------------------
# 7. EVALUATE BOTH MODELS
# --------------------------------------------------

evaluate_model(
    "DUMMY BASELINE",
    y_test,
    dummy_predictions
)

evaluate_model(
    "LOGISTIC REGRESSION",
    y_test,
    y_pred,
    y_probability
)

# --------------------------------------------------
# 8. SAVE MODEL
# --------------------------------------------------

joblib.dump(
    model,
    MODEL_DIR / "day30_logistic_regression.pkl"
)

print("\nModel saved successfully:")
print(MODEL_DIR / "day30_logistic_regression.pkl")

print("\nLogistic Regression training completed.")
