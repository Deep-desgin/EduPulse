
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EduPulse | Analytics",
    page_icon="🎓",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "Processed"
REPORTS = ROOT / "reports"
FAIRNESS = REPORTS / "fairness"
FIGURES = REPORTS / "figures"
HISTORY_FILE = DATA / "prediction_history.csv"


# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background: #1B2230;
    border: 1px solid #30394A;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stSidebar"] {
    background-color: #151B26;
}

h1, h2, h3 {
    color: #D6C8FF;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    features = pd.read_csv(
        DATA / "day30_student_features.csv"
    )

    predictions = pd.read_csv(
        DATA / "day30_final_predictions.csv"
    )

    fairness = pd.read_csv(
        FAIRNESS / "day30_fairness_metrics.csv"
    )

    comparison = pd.read_csv(
        DATA / "day30_model_comparison.csv"
    )

    shap_data = pd.read_csv(
        DATA / "day30_shap_feature_importance.csv"
    )

    return (
        features,
        predictions,
        fairness,
        comparison,
        shap_data
    )


try:
    (
        features,
        predictions,
        fairness,
        comparison,
        shap_data
    ) = load_data()

except FileNotFoundError as error:

    st.error(f"Required project file not found: {error}")
    st.info("Check your data/Processed and reports/fairness folders.")
    st.stop()


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🎓 EduPulse")

st.sidebar.caption(
    "Student Success Analytics"
)


page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Student Engagement",
        "Model Performance",
        "Model Comparison",
        "SHAP Explainability",
        "Student Risk Prediction",
        "Prediction History",
        "Fairness Analysis"
    ]
)


st.sidebar.divider()

st.sidebar.info(
    "Dataset: Open University Learning Analytics Dataset (OULAD)"
)


# ==========================================
# 5. MAIN HEADER
# ==========================================

st.title("🎓 EduPulse")

st.markdown(
    "### Intelligent Student Success Prediction & Learning Analytics"
)

st.caption(
    "Understanding student engagement and predicting "
    "withdrawal risk using Day-30 learning data."
)

st.divider()


# ==========================================
# 6. OVERVIEW
# ==========================================

if page == "Overview":

    st.header("Project Overview")

    total = len(features)

    withdrawals = int(
        features["target_withdrawal"].sum()
    )

    non_withdrawals = total - withdrawals

    withdrawal_rate = (
        withdrawals / total * 100
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Eligible Registrations",
        f"{total:,}"
    )

    c2.metric(
        "Future Withdrawals",
        f"{withdrawals:,}"
    )

    c3.metric(
        "Non-Withdrawals",
        f"{non_withdrawals:,}"
    )

    c4.metric(
        "Withdrawal Rate",
        f"{withdrawal_rate:.2f}%"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Student Outcome Distribution")

        outcome_data = pd.DataFrame({
            "Outcome": [
                "No Withdrawal",
                "Withdrawal"
            ],
            "Students": [
                non_withdrawals,
                withdrawals
            ]
        })

        fig = px.pie(
            outcome_data,
            names="Outcome",
            values="Students",
            hole=0.55,
            color_discrete_sequence=[
                "#36CFC9",
                "#FF6B81"
            ]
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        st.subheader("Project Information")

        st.markdown("""
        **Objective:** Predict student withdrawal after the
        first 30 days of a course.

        **Dataset:** Open University Learning Analytics Dataset.

        **Machine Learning:** Logistic Regression, Decision Tree
        and Random Forest.

        **Explainability:** SHAP.

        **Fairness:** Gender, age, education and disability analysis.
        """)

    st.info(
        "The prediction target represents withdrawal after Day 30 "
        "among registrations eligible at the Day-30 cutoff."
    )


# ==========================================
# 7. STUDENT ENGAGEMENT
# ==========================================

elif page == "Student Engagement":

    st.header("Student Engagement Analytics")

    st.write(
        "Explore student learning activity during the first 30 days."
    )

    required_columns = [
        "clicks_day_30",
        "active_days_30",
        "active_day_percentage_30",
        "target_withdrawal"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in features.columns
    ]

    if missing_columns:

        st.error(
            f"Missing required columns: {missing_columns}"
        )

        st.stop()

    engagement = features.copy()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Average Clicks",
        f"{engagement['clicks_day_30'].mean():,.1f}"
    )

    c2.metric(
        "Average Active Days",
        f"{engagement['active_days_30'].mean():.1f}"
    )

    c3.metric(
        "Average Active Day %",
        f"{engagement['active_day_percentage_30'].mean():.1f}%"
    )

    st.divider()

    engagement["Outcome"] = engagement[
        "target_withdrawal"
    ].map({
        0: "No Withdrawal",
        1: "Withdrawal"
    })

    st.subheader("Engagement by Student Outcome")

    left, right = st.columns(2)

    with left:

        fig = px.box(
            engagement,
            x="Outcome",
            y="clicks_day_30",
            color="Outcome",
            title="Day-30 Click Distribution"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        fig = px.box(
            engagement,
            x="Outcome",
            y="active_days_30",
            color="Outcome",
            title="Active Days Distribution"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.subheader("Clicks vs Active Days")

    fig = px.scatter(
        engagement,
        x="clicks_day_30",
        y="active_days_30",
        color="Outcome",
        opacity=0.5,
        title="Student Engagement Distribution",
        color_discrete_sequence=[
            "#36CFC9",
            "#FF6B81"
        ]
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "These are descriptive associations, not evidence that "
        "engagement causes student success or withdrawal."
    )


# ==========================================
# 8. MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("Machine Learning Performance")

    st.write(
        "Final tuned Random Forest evaluation on the "
        "held-out 2014J presentation."
    )

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score
    )

    actual = predictions["actual_withdrawal"]

    predicted = predictions["predicted_withdrawal"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Accuracy",
        f"{accuracy_score(actual, predicted):.2%}"
    )

    c2.metric(
        "Precision",
        f"{precision_score(actual, predicted, zero_division=0):.2%}"
    )

    c3.metric(
        "Recall",
        f"{recall_score(actual, predicted, zero_division=0):.2%}"
    )

    c4, c5 = st.columns(2)

    c4.metric(
        "F1 Score",
        f"{f1_score(actual, predicted, zero_division=0):.2%}"
    )

    c5.metric(
        "ROC-AUC",
        "0.6430"
    )

    st.caption(
        "PR-AUC: 0.2783"
    )

    st.warning(
        "The model has preliminary predictive performance. "
        "Predictions should not be treated as definitive student outcomes."
    )


# ==========================================
# 9. MODEL COMPARISON
# ==========================================

elif page == "Model Comparison":

    st.header("Model Comparison")

    st.write(
        "Compare Logistic Regression, Decision Tree "
        "and Random Forest using the saved comparison results."
    )

    metric_options = [
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "PR-AUC"
    ]

    st.subheader("Performance Metrics")

    selected_metric = st.selectbox(
        "Select Evaluation Metric",
        metric_options
    )

    fig = px.bar(
        comparison,
        x="Model",
        y=selected_metric,
        color="Model",
        text=comparison[selected_metric].map(
            lambda value: f"{value:.3f}"
        ),
        title=f"Model Comparison - {selected_metric}"
    )

    fig.update_layout(
        yaxis_range=[0, 1],
        showlegend=False,
        xaxis_title="Machine Learning Model",
        yaxis_title=selected_metric
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.subheader("Overall Model Performance")

    metric_data = comparison.melt(
        id_vars=["Model"],
        value_vars=metric_options,
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        metric_data,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="Comparison Across All Metrics"
    )

    fig.update_layout(
        yaxis_range=[0, 1]
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.subheader("Detailed Comparison")

    st.dataframe(
        comparison.round(4),
        width="stretch",
        hide_index=True
    )

    st.info(
        "These comparison results are from the saved model "
        "comparison experiment. The final held-out 2014J "
        "evaluation is reported separately."
    )


# ==========================================
# 10. SHAP EXPLAINABILITY
# ==========================================

elif page == "SHAP Explainability":

    st.header("SHAP Model Explainability")

    st.write(
        "Explore which features contributed most to the "
        "Random Forest model's predictions."
    )

    shap_data = shap_data.copy()

    # Remove preprocessing prefixes

    shap_data["display_feature"] = (
        shap_data["feature"]
        .str.replace(
            "numeric__",
            "",
            regex=False
        )
        .str.replace(
            "categorical__",
            "",
            regex=False
        )
    )

    # Convert technical names into readable labels

    feature_labels = {

        "average_score_30":
            "Average Assessment Score",

        "average_score_missing":
            "Assessment Score Missing",

        "active_day_percentage_30":
            "Active Day Percentage",

        "assessment_attempts_30":
            "Assessment Attempts",

        "active_days_30":
            "Active Days",

        "inactive_days_30":
            "Inactive Days",

        "clicks_day_30":
            "Total VLE Clicks",

        "code_module_AAA":
            "Module AAA",

        "code_module_BBB":
            "Module BBB",

        "code_module_CCC":
            "Module CCC",

        "code_module_DDD":
            "Module DDD",

        "code_module_EEE":
            "Module EEE",

        "code_module_FFF":
            "Module FFF",

        "code_module_GGG":
            "Module GGG",

        "code_presentation_2013B":
            "Presentation 2013B",

        "code_presentation_2013J":
            "Presentation 2013J"
    }

    shap_data["display_feature"] = (
        shap_data["display_feature"]
        .replace(feature_labels)
    )

    shap_data = shap_data.sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    # Top feature

    top_feature = shap_data.iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Features Analysed",
        len(shap_data)
    )

    c2.metric(
        "Top Mean Absolute SHAP",
        f"{top_feature['mean_absolute_shap']:.4f}"
    )

    c3.metric(
        "Top Feature Rank",
        "1"
    )

    st.success(
        f"Most Influential Feature: {top_feature['display_feature']}"
    )

    st.divider()

    st.subheader("Feature Importance Ranking")

    chart_data = shap_data.sort_values(
        "mean_absolute_shap",
        ascending=True
    )

    fig = px.bar(
        chart_data,
        x="mean_absolute_shap",
        y="display_feature",
        orientation="h",
        color="mean_absolute_shap",
        color_continuous_scale="Purples",
        title="Mean Absolute SHAP Values"
    )

    fig.update_layout(
        xaxis_title="Mean Absolute SHAP Value",
        yaxis_title="Feature",
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    # Top five features

    st.subheader("Top 5 Influential Features")

    top_five = shap_data.head(5).copy()

    top_five = top_five.rename(
        columns={
            "display_feature": "Feature",
            "mean_absolute_shap": "Mean Absolute SHAP"
        }
    )

    st.dataframe(
        top_five[
            ["Feature", "Mean Absolute SHAP"]
        ].round(5),
        width="stretch",
        hide_index=True
    )

    st.divider()

    # Original SHAP summary plot

    st.subheader("SHAP Summary Plot")

    summary_path = (
        FIGURES / "day30_shap_summary.png"
    )

    if summary_path.exists():

        st.image(
            str(summary_path),
            caption=(
                "SHAP summary plot based on a sample "
                "of the 2014J test cohort"
            ),
            width="stretch"
        )

    else:

        st.warning(
            "SHAP summary image was not found in reports/figures."
        )

    st.info(
        "Mean absolute SHAP values measure the magnitude "
        "of feature contributions. They do not show whether "
        "a feature increases or decreases withdrawal risk, "
        "and do not establish causality."
    )

    st.caption(
        "The SHAP analysis uses a sample of the held-out "
        "2014J cohort. Feature importance is model-specific."
    )


# ==========================================
# STUDENT RISK PREDICTION
# ==========================================

elif page == "Student Risk Prediction":

    import joblib
    import numpy as np

    st.header("Student Withdrawal Risk Prediction")

    st.write(
        "Enter a student's learning activity during the first "
        "30 days to estimate their future withdrawal risk."
    )

    # Load trained pipeline
    @st.cache_resource
    def load_prediction_model():

        model_path = ROOT / "models" / "day30_random_forest_tuned.pkl"

        return joblib.load(model_path)

    try:
        model = load_prediction_model()

    except Exception as error:
        st.error(f"Could not load model: {error}")
        st.stop()

    st.info(
        "Enter information available by the Day-30 cutoff only."
    )

    # Input form
    with st.form("student_prediction_form"):

        st.subheader("Course Information")

        col1, col2 = st.columns(2)

        with col1:
            code_module = st.selectbox(
                "Course Module",
                ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
            )

        with col2:
            code_presentation = st.selectbox(
                "Course Presentation",
                ["2013B", "2013J", "2014B", "2014J"]
            )

        st.subheader("Student Engagement")

        col1, col2 = st.columns(2)

        with col1:
            clicks = st.number_input(
                "Total VLE Clicks (Day 0–30)",
                min_value=0,
                value=300
            )

            active_days = st.number_input(
                "Active Days",
                min_value=0,
                max_value=31,
                value=12
            )

            registration_date = st.number_input(
                "Days from course start to registration",
                min_value=-30,
                max_value=30,
                value=0
            )

        with col2:
            assessment_attempts = st.number_input(
                "Assessment Attempts",
                min_value=0,
                value=1
            )

            score_available = st.checkbox(
                "Assessment score available by Day 30",
                value=True
            )

            if score_available:
                average_score = st.number_input(
                    "Average Assessment Score",
                    min_value=0.0,
                    max_value=100.0,
                    value=75.0
                )
            else:
                average_score = np.nan

        submitted = st.form_submit_button(
            "Predict Withdrawal Risk",
            type="primary",
            width="stretch"
        )

    if submitted:

        # Validate input
        if active_days > 31:
            st.error("Active days cannot exceed 31.")

        else:

            observable_days = 31 - max(
                0,
                min(registration_date, 30)
            )

            observable_days = max(
                1,
                observable_days
            )

            if active_days > observable_days:
                st.error(
                    "Active days cannot exceed observable days "
                    "for this registration date."
                )

            else:

                inactive_days = observable_days - active_days

                active_percentage = (
                    active_days / observable_days * 100
                )

                input_data = pd.DataFrame([{

                    "clicks_day_30": clicks,

                    "active_days_30": active_days,

                    "observable_days_30": observable_days,

                    "inactive_days_30": inactive_days,

                    "active_day_percentage_30": active_percentage,

                    "assessment_attempts_30": assessment_attempts,

                    "average_score_30": average_score,

                    "average_score_missing": int(
                        not score_available
                    ),

                    "date_registration_missing": 0,

                    "code_module": code_module,

                    "code_presentation": code_presentation

                }])

                try:

                    probability = model.predict_proba(
                        input_data
                    )[0][1]

                    # Save this prediction to persistent CSV history
                    if probability >= 0.60:
                        risk_level = "Higher"
                    elif probability >= 0.30:
                        risk_level = "Moderate"
                    else:
                        risk_level = "Lower"

                    history_record = pd.DataFrame([{
                        "prediction_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "code_module": code_module,
                        "code_presentation": code_presentation,
                        "clicks_day_30": clicks,
                        "active_days_30": active_days,
                        "registration_date": registration_date,
                        "assessment_attempts_30": assessment_attempts,
                        "average_score_30": average_score,
                        "average_score_missing": int(not score_available),
                        "withdrawal_probability": probability,
                        "risk_level": risk_level
                    }])

                    if HISTORY_FILE.exists():
                        existing_history = pd.read_csv(HISTORY_FILE)
                        updated_history = pd.concat(
                            [existing_history, history_record],
                            ignore_index=True
                        )
                    else:
                        updated_history = history_record

                    updated_history.to_csv(HISTORY_FILE, index=False)

                    st.success("Prediction saved to Prediction History.")

                    st.divider()

                    st.subheader("Prediction Result")

                    st.metric(
                        "Estimated Withdrawal Probability",
                        f"{probability:.2%}"
                    )

                    # Illustrative risk bands
                    if probability >= 0.60:

                        st.error(
                            "HIGHER ESTIMATED RISK"
                        )

                        st.write(
                            "The model estimates a relatively high "
                            "withdrawal probability."
                        )

                    elif probability >= 0.30:

                        st.warning(
                            "MODERATE ESTIMATED RISK"
                        )

                        st.write(
                            "The model estimates a moderate "
                            "withdrawal probability."
                        )

                    else:

                        st.success(
                            "LOWER ESTIMATED RISK"
                        )

                        st.write(
                            "The model estimates a relatively low "
                            "withdrawal probability."
                        )

                    st.caption(
                        "These risk bands are illustrative, not "
                        "validated intervention thresholds. The model "
                        "has preliminary test performance and its "
                        "probabilities should not be treated as "
                        "calibrated individual risk estimates."
                    )

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )

# ==========================================
# 11. PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.header("Prediction History")

    st.write(
        "Review previously saved student risk predictions "
        "and export the records for further analysis."
    )

    if HISTORY_FILE.exists():

        history = pd.read_csv(HISTORY_FILE)

        if history.empty:
            st.info("No prediction records are available yet.")
        else:
            st.metric("Saved Predictions", f"{len(history):,}")

            if "withdrawal_probability" in history.columns:
                average_probability = history[
                    "withdrawal_probability"
                ].mean()

                st.metric(
                    "Average Estimated Withdrawal Probability",
                    f"{average_probability:.2%}"
                )

            st.subheader("Saved Prediction Records")

            display_history = history.copy()

            if "withdrawal_probability" in display_history.columns:
                display_history["withdrawal_probability"] = (
                    display_history["withdrawal_probability"].map(
                        lambda value: f"{value:.2%}"
                    )
                )

            st.dataframe(
                display_history,
                width="stretch",
                hide_index=True
            )

            csv_data = history.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Prediction History (CSV)",
                data=csv_data,
                file_name="edupulse_prediction_history.csv",
                mime="text/csv",
                width="stretch"
            )

            st.divider()

            st.subheader("Manage History")

            confirm_clear = st.checkbox(
                "I understand this will permanently delete all saved prediction records."
            )

            if st.button(
                "Clear Prediction History",
                disabled=not confirm_clear,
                type="secondary"
            ):
                HISTORY_FILE.unlink(missing_ok=True)
                st.success("Prediction history cleared.")
                st.rerun()

    else:
        st.info(
            "No prediction history yet. Go to Student Risk Prediction "
            "and submit a prediction to create your first record."
        )


# ==========================================
# 12. FAIRNESS ANALYSIS
# ==========================================

elif page == "Fairness Analysis":

    st.header("Model Fairness Analysis")

    attribute = st.selectbox(
        "Choose Demographic Attribute",
        fairness["attribute"].unique()
    )

    subset = fairness[
        fairness["attribute"] == attribute
    ].copy()

    st.subheader("Withdrawal Recall by Group")

    fig = px.bar(
        subset,
        x="group",
        y="recall",
        error_y=(
            subset["recall_ci_upper"]
            - subset["recall"]
        ),
        error_y_minus=(
            subset["recall"]
            - subset["recall_ci_lower"]
        ),
        text=subset["recall"].map(
            lambda value: f"{value:.1%}"
        ),
        title="Recall with 95% Wilson Confidence Intervals",
        color="group"
    )

    fig.update_layout(
        yaxis_range=[0, 1],
        showlegend=False,
        xaxis_title=attribute,
        yaxis_title="Recall"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.subheader("Detailed Fairness Metrics")

    display_columns = [
        "group",
        "sample_size",
        "withdrawal_rate",
        "selection_rate",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "false_negative_rate",
        "recall_ci_lower",
        "recall_ci_upper"
    ]

    display_data = subset[
        display_columns
    ].copy()

    st.dataframe(
        display_data.round(4),
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Confidence intervals measure sampling uncertainty. "
        "Group differences alone do not establish discrimination."
    )


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "EduPulse | Data Science Project | OULAD Dataset"
)
