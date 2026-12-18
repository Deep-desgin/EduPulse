
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "Processed"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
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

# --------------------------------------------------
# 3. CHRONOLOGICAL SPLIT
# --------------------------------------------------

train_mask = df["code_presentation"].isin(["2013B", "2013J"])
val_mask = df["code_presentation"] == "2014B"

X_train, y_train = X.loc[train_mask], y.loc[train_mask]
X_val, y_val = X.loc[val_mask], y.loc[val_mask]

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
    ("imputer", SimpleImputer(strategy="median"))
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
# 5. HYPERPARAMETER EXPERIMENTS
# --------------------------------------------------

experiments = [
    {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 20},
    {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 20},
    {"n_estimators": 300, "max_depth": 16, "min_samples_leaf": 10},
    {"n_estimators": 500, "max_depth": 12, "min_samples_leaf": 10},
    {"n_estimators": 500, "max_depth": 16, "min_samples_leaf": 20},
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 30}
]

results = []
best_model = None
best_score = -1

# --------------------------------------------------
# 6. TRAIN AND VALIDATE
# --------------------------------------------------

for i, params in enumerate(experiments, start=1):

    print(f"\nExperiment {i}: {params}")

    classifier = RandomForestClassifier(
        **params,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    best_threshold = 0.50
    best_f1 = -1

    for threshold in np.arange(0.20, 0.81, 0.05):

        predictions = (probabilities >= threshold).astype(int)

        score = f1_score(
            y_val,
            predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    predictions = (probabilities >= best_threshold).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    roc = roc_auc_score(y_val, probabilities)
    pr = average_precision_score(y_val, probabilities)

    results.append({
        **params,
        "threshold": best_threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": best_f1,
        "roc_auc": roc,
        "pr_auc": pr
    })

    print("Selected threshold:", best_threshold)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(best_f1, 4))
    print("ROC-AUC:", round(roc, 4))
    print("PR-AUC:", round(pr, 4))

    if best_f1 > best_score:
        best_score = best_f1
        best_model = pipeline

# --------------------------------------------------
# 7. SAVE VALIDATION RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_score",
    ascending=False
)

print("\n--- RANDOM FOREST TUNING RESULTS ---")
print(results_df.to_string(index=False))

results_df.to_csv(
    DATA / "day30_random_forest_tuning_results.csv",
    index=False
)

joblib.dump(
    best_model,
    MODEL_DIR / "day30_random_forest_tuned.pkl"
)

print("\nBest validation F1-score:", round(best_score, 4))
print("Best model saved successfully.")
