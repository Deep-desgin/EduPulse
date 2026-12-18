
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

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

MODEL_DIR.mkdir(parents=True, exist_ok=True)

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
test_mask = df["code_presentation"] == "2014J"

X_train, y_train = X.loc[train_mask], y.loc[train_mask]
X_val, y_val = X.loc[val_mask], y.loc[val_mask]
X_test, y_test = X.loc[test_mask], y.loc[test_mask]

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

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
# 5. DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=30,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=20,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    )
}

results = []
fitted_models = {}

# --------------------------------------------------
# 6. TRAIN, VALIDATE AND TEST
# --------------------------------------------------

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    # Validation probabilities
    val_prob = pipeline.predict_proba(X_val)[:, 1]

    # Select threshold using validation F1
    best_threshold = 0.50
    best_f1 = -1

    for threshold in np.arange(0.20, 0.81, 0.05):

        val_pred = (val_prob >= threshold).astype(int)

        score = f1_score(
            y_val,
            val_pred,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    # Final test evaluation
    test_prob = pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_threshold).astype(int)

    precision = precision_score(
        y_test, test_pred, zero_division=0
    )

    recall = recall_score(
        y_test, test_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, test_pred, zero_division=0
    )

    roc = roc_auc_score(y_test, test_prob)
    pr = average_precision_score(y_test, test_prob)

    results.append({
        "Model": name,
        "Threshold": best_threshold,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc,
        "PR-AUC": pr
    })

    fitted_models[name] = pipeline

    print("\nSelected threshold:", best_threshold)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc, 4))
    print("PR-AUC:", round(pr, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_pred))

    safe_name = name.lower().replace(" ", "_")

    joblib.dump(
        pipeline,
        MODEL_DIR / f"day30_{safe_name}_pipeline.pkl"
    )

# --------------------------------------------------
# 7. MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    DATA / "day30_model_comparison.csv",
    index=False
)

print("\nComparison saved successfully.")
print("day30_model_comparison.csv")
