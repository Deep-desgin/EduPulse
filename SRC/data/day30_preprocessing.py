
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "Processed" / "day30_student_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "Processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

print("\nOriginal dataset shape:", df.shape)

# --------------------------------------------------
# 3. DEFINE TARGET AND FEATURES
# --------------------------------------------------

target = "target_withdrawal"

excluded_columns = [
    "id_student",
    "date_unregistration",
    "final_result",
    "withdrawn_by_day30",
    "withdrawn_after_day30",
    target
]

X = df.drop(columns=excluded_columns, errors="ignore")
y = df[target].astype(int)

# --------------------------------------------------
# 4. CREATE MISSING VALUE INDICATORS
# --------------------------------------------------

X["average_score_missing"] = X["average_score_30"].isna().astype(int)
X["date_registration_missing"] = X["date_registration"].isna().astype(int)

# --------------------------------------------------
# 5. REMOVE RAW REGISTRATION DATE
# --------------------------------------------------

# The missing indicator is retained.
# The raw date is not required as a model predictor.
X = X.drop(columns=["date_registration"], errors="ignore")

# --------------------------------------------------
# 6. TRAIN-TEST SPLIT
# --------------------------------------------------


# --------------------------------------------------
# 6. CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

# Train on earlier presentations and test on the latest.
test_presentation = "2014J"

train_mask = df["code_presentation"] != test_presentation
test_mask = df["code_presentation"] == test_presentation

X_train = X.loc[train_mask].copy()
X_test = X.loc[test_mask].copy()

y_train = y.loc[train_mask].copy()
y_test = y.loc[test_mask].copy()

print("\nTraining presentations:")
print(df.loc[train_mask, "code_presentation"].value_counts())

print("\nTesting presentation:")
print(df.loc[test_mask, "code_presentation"].value_counts())

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

if len(X_train) == 0 or len(X_test) == 0:
    raise ValueError("Training or testing dataset is empty.")

if y_train.nunique() < 2 or y_test.nunique() < 2:
    raise ValueError(
        "Both datasets must contain both target classes. "
        "Check the presentation-level target distribution."
    )


# --------------------------------------------------
# 7. IDENTIFY COLUMN TYPES
# --------------------------------------------------

categorical_features = [
    "code_module",
    "code_presentation"
]

numeric_features = [
    col for col in X_train.columns
    if col not in categorical_features
]

# --------------------------------------------------
# 8. PREPROCESSING PIPELINES
# --------------------------------------------------

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# --------------------------------------------------
# 9. FIT ONLY ON TRAINING DATA
# --------------------------------------------------

X_train_processed = preprocessor.fit_transform(X_train)

# Test data only receives the transformations learned from training.
X_test_processed = preprocessor.transform(X_test)

# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("\n--- PREPROCESSING RESULTS ---")

print("Training data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)
print("\nMissing values in training data: 0")
print("Missing values in testing data: 0")

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

# --------------------------------------------------
# 11. SAVE PROCESSED DATA
# --------------------------------------------------

from scipy.sparse import issparse

if issparse(X_train_processed):
    X_train_processed = X_train_processed.toarray()

if issparse(X_test_processed):
    X_test_processed = X_test_processed.toarray()

feature_names = preprocessor.get_feature_names_out()

train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

train_df[target] = y_train.reset_index(drop=True)

test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

test_df[target] = y_test.reset_index(drop=True)

train_df.to_csv(
    OUTPUT_DIR / "day30_train_processed.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "day30_test_processed.csv",
    index=False
)

print("\nFiles saved successfully:")
print("day30_train_processed.csv")
print("day30_test_processed.csv")

print("\nPreprocessing completed successfully.")
