# 🎓 EduPulse – Intelligent Student Success Prediction & Learning Analytics

**EduPulse** is a machine learning-powered student analytics platform designed to analyse learning engagement and identify students who may be at risk of withdrawing from their courses.

The project uses the **Open University Learning Analytics Dataset (OULAD)** to study student behaviour, build predictive models, explain model decisions, and present insights through an interactive Streamlit dashboard.

🔗 **Live Dashboard:** https://edupulse-fmn9sngdrkat6y59gsj4rg.streamlit.app/

🔗 **GitHub Repository:** https://github.com/Deep-desgin/EduPulse

---

## 📌 Project Objectives

- Analyse student engagement and academic performance.
- Identify patterns associated with student withdrawal.
- Predict withdrawal risk using the first 30 days of learning data.
- Compare multiple machine learning algorithms.
- Explain model predictions using SHAP.
- Evaluate model performance across demographic groups.
- Present analytical results through an interactive dashboard.

## 🚀 Key Features

### 1. Student Engagement Analytics
- Analyse student VLE activity.
- Explore weekly engagement patterns.
- Examine assessment participation and performance.
- Compare student outcomes across courses and presentations.

### 2. Student Withdrawal Prediction
- Predict potential withdrawal using Day-30 learning information.
- Generate estimated withdrawal probabilities.
- Use a tuned Random Forest classification pipeline.
- Provide an interactive student risk prediction interface.

### 3. Machine Learning Model Comparison
Three classification models were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

### 4. SHAP Explainability
- Identify influential model features.
- Understand the contribution of different features to model predictions.
- Present global feature importance.

### 5. Fairness Analysis
- Evaluate model performance across demographic groups.
- Compare recall and other classification metrics.
- Examine uncertainty using confidence intervals.

### 6. Prediction History
- View previously generated predictions.
- Review prediction records.
- Export prediction history where supported.

---

## 📊 Model Performance

The final tuned Random Forest model was evaluated on the unseen **2014J test presentation**.

| Metric | Score |
|---|---:|
| Accuracy | 63.11% |
| Precision | 26.35% |
| Recall | 56.72% |
| F1 Score | 35.98% |
| ROC-AUC | 64.30% |
| PR-AUC | 27.83% |

**Selected model:** Random Forest

**Configuration:** 200 estimators, maximum depth 8, minimum samples per leaf 20.

The model uses a classification threshold of 0.50.

*Note: These are preliminary predictive results. The model has limitations and should be treated as a decision-support tool rather than a definitive measure of student outcomes.*

---

## 🗂️ Dataset

This project uses the **Open University Learning Analytics Dataset (OULAD)**.

The dataset contains information about:

- Student demographics
- Course registrations
- Assessment submissions and scores
- Virtual Learning Environment (VLE) interactions
- Course information
- Final student results

The Day-30 prediction dataset contains **27,466 eligible student registrations**, including 4,945 registrations labelled as future withdrawals.

The prediction target is based on withdrawal registration dates rather than simply using the final course result.

**Dataset source:** [Open University Learning Analytics Dataset](https://analyse.kmi.open.ac.uk/open_dataset)

---

## 🧠 Machine Learning Methodology

The project follows these major stages:

1. Data collection and exploration
2. Data cleaning and preprocessing
3. Day-30 feature engineering
4. Chronological training, validation and testing
5. Model development and comparison
6. Hyperparameter and threshold tuning
7. Final model evaluation
8. SHAP explainability
9. Demographic fairness analysis
10. Interactive dashboard development

The final evaluation uses 2014J as an unseen test presentation, while earlier presentations are used for training and validation.

### Important Features

- Total VLE clicks during the first 30 days
- Active learning days
- Inactive learning days
- Active day percentage
- Assessment attempts
- Average assessment score
- Course module
- Course presentation
- Missing-data indicators

Post-Day-30 information is excluded from the prediction features.

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Dashboard | Streamlit |
| Model Storage | Joblib |
| Version Control | Git, GitHub |

---

## 📁 Project Structure

```text
EduPulse/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── Raw/
│   └── Processed/
│
├── SRC/
│   └── data/
│       ├── data exploration scripts
│       ├── feature engineering scripts
│       ├── model training scripts
│       ├── model evaluation scripts
│       ├── SHAP analysis
│       └── fairness analysis
│
├── models/
│   └── trained model pipelines
│
├── reports/
│   ├── figures/
│   └── fairness/
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/Deep-desgin/EduPulse.git
```

### 2. Navigate to the project directory

```bash
cd EduPulse
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download OULAD from its official source and place the required raw CSV files inside:

```text
data/Raw/
```

### 5. Launch the Streamlit dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard will open in your browser.

---

## 📈 Project Limitations

- Predictive performance is moderate and requires further improvement.
- The model is evaluated on a specific chronological test presentation.
- Predicted probabilities are not calibrated probabilities.
- Risk categories are illustrative and should not be interpreted as validated intervention thresholds.
- Demographic performance differences require careful interpretation, particularly for smaller groups.
- Predictions should support human decision-making, not replace academic judgement.

---

## 🎯 Future Improvements

- Improve model performance through additional experiments.
- Investigate probability calibration.
- Develop personalized student intervention recommendations.
- Add more advanced explainability techniques.
- Improve dashboard reporting and monitoring.
- Evaluate generalization on additional datasets.

---

## 👨‍💻 Author

**Suvadeep Maity**

B.Sc. (Hons.) Data Science

Techno India University

**Project:** EduPulse – Intelligent Student Success Prediction & Learning Analytics

[GitHub Profile](https://github.com/Deep-desgin)

---

⭐ If you find this project interesting, feel free to explore the repository and the live dashboard.


## 🏗️ System Architecture

The following diagram represents the complete workflow of EduPulse.

```mermaid
flowchart TD
    A["OULAD Dataset"] --> B["Data Preprocessing"]
    B --> C["Day-30 Feature Engineering"]
    C --> D["Machine Learning Models"]
    D --> E["Model Evaluation"]
    D --> F["SHAP Explainability"]
    D --> G["Fairness Analysis"]
    E --> H["Streamlit Dashboard"]
    F --> H
    G --> H
    H --> I["Student Risk Prediction"]
    H --> J["Prediction History"]
```
