
import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "Processed"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

X["average_score_missing"] = (
    X["average_score_30"].isna().astype(int)
)

X["date_registration_missing"] = (
    X["date_registration"].isna().astype(int)
)

X = X.drop(columns=["date_registration"], errors="ignore")

# Use only the final test presentation.
test_mask = df["code_presentation"] == "2014J"
X_test = X.loc[test_mask].copy()

# --------------------------------------------------
# 3. LOAD TRAINED RANDOM FOREST PIPELINE
# --------------------------------------------------

model = joblib.load(
    MODEL_DIR / "day30_random_forest_tuned.pkl"
)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# --------------------------------------------------
# 4. TRANSFORM TEST DATA
# --------------------------------------------------

X_transformed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

X_transformed = pd.DataFrame(
    X_transformed,
    columns=feature_names,
    index=X_test.index
)

# --------------------------------------------------
# 5. SELECT A SAMPLE
# --------------------------------------------------

# Limit sample size to control computation time.
X_sample = X_transformed.sample(
    n=min(1000, len(X_transformed)),
    random_state=42
)

# --------------------------------------------------
# 6. SHAP EXPLAINER
# --------------------------------------------------

explainer = shap.TreeExplainer(classifier)

shap_values = explainer.shap_values(X_sample)

# Binary classifier: select withdrawal-class explanations.
if isinstance(shap_values, list):
    withdrawal_shap = shap_values[1]
elif len(shap_values.shape) == 3:
    withdrawal_shap = shap_values[:, :, 1]
else:
    withdrawal_shap = shap_values

# --------------------------------------------------
# 7. SHAP SUMMARY PLOT
# --------------------------------------------------

shap.summary_plot(
    withdrawal_shap,
    X_sample,
    show=False,
    max_display=15
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "day30_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 8. FEATURE IMPORTANCE
# --------------------------------------------------

importance = pd.DataFrame({
    "feature": feature_names,
    "mean_absolute_shap": abs(withdrawal_shap).mean(axis=0)
})

importance = importance.sort_values(
    by="mean_absolute_shap",
    ascending=False
)

print("\n--- TOP 15 SHAP FEATURES ---")
print(importance.head(15).to_string(index=False))

importance.to_csv(
    DATA / "day30_shap_feature_importance.csv",
    index=False
)

print("\nSHAP analysis completed.")
print("Saved: reports/figures/day30_shap_summary.png")
print("Saved: data/Processed/day30_shap_feature_importance.csv")
