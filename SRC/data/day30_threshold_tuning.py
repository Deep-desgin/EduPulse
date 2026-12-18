
import pandas as pd
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "Processed"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. LOAD ORIGINAL DAY-30 DATA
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

# Missing indicators
X["average_score_missing"] = X["average_score_30"].isna().astype(int)
X["date_registration_missing"] = X["date_registration"].isna().astype(int)

X = X.drop(columns=["date_registration"], errors="ignore")

# --------------------------------------------------
# 3. CHRONOLOGICAL SPLIT
# --------------------------------------------------

train_mask = df["code_presentation"].isin(["2013B", "2013J"])
validation_mask = df["code_presentation"] == "2014B"
test_mask = df["code_presentation"] == "2014J"

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_val = X.loc[validation_mask]
y_val = y.loc[validation_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

print("\n--- DATA SPLIT ---")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nValidation target distribution:")
print(y_val.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

categorical_features = [
    "code_module",
    "code_presentation"
]

numeric_features = [
    col for col in X_train.columns
    if col not in categorical_features
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# --------------------------------------------------
# 5. TRAIN LOGISTIC REGRESSION
# --------------------------------------------------

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

model.fit(X_train, y_train)

# --------------------------------------------------
# 6. VALIDATION PROBABILITIES
# --------------------------------------------------

val_prob = model.predict_proba(X_val)[:, 1]

print("\n--- VALIDATION THRESHOLD RESULTS ---")

threshold_results = []

for threshold in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:

    val_pred = (val_prob >= threshold).astype(int)

    precision = precision_score(y_val, val_pred, zero_division=0)
    recall = recall_score(y_val, val_pred, zero_division=0)
    f1 = f1_score(y_val, val_pred, zero_division=0)

    threshold_results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )

results_df = pd.DataFrame(threshold_results)

# Select threshold with highest validation F1
best_row = results_df.loc[results_df["f1_score"].idxmax()]
best_threshold = float(best_row["threshold"])

print("\nSelected threshold:", best_threshold)

# --------------------------------------------------
# 7. FINAL TEST EVALUATION
# --------------------------------------------------

test_prob = model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= best_threshold).astype(int)

print("\n--- FINAL TEST RESULTS: 2014J ---")

print("Threshold:", best_threshold)
print("Precision:", round(precision_score(y_test, test_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, test_pred, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_test, test_pred, zero_division=0), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, test_prob), 4))
print("PR-AUC:", round(average_precision_score(y_test, test_prob), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_pred))

# --------------------------------------------------
# 8. SAVE RESULTS AND COMPLETE PIPELINE
# --------------------------------------------------

results_df.to_csv(
    DATA / "day30_threshold_validation_results.csv",
    index=False
)

joblib.dump(
    model,
    MODEL_DIR / "day30_logistic_pipeline.pkl"
)

print("\nSaved:")
print("day30_threshold_validation_results.csv")
print("models/day30_logistic_pipeline.pkl")

print("\nThreshold tuning completed.")
