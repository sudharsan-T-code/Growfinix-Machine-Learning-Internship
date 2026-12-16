# Task 1 – Heart Disease Prediction

**Machine Learning Internship – Growfinix Technology**

An interactive machine learning application that predicts the presence of heart disease using the UCI Heart Disease Cleveland dataset.

## Objective
Build and evaluate machine learning classification models to predict heart disease.

## Dataset
- Source: UCI Machine Learning Repository
- Dataset: Heart Disease – Cleveland
- Records: 303
- Input features: 13
- Target: Binary classification (`num > 0`)

## Technologies
- Python 3.12
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit
- ucimlrepo

## Algorithms
1. Logistic Regression
2. Support Vector Machine (SVM)

## Data Preprocessing
- Numerical missing values: Median imputation
- Categorical missing values: Most-frequent imputation
- Numerical features: StandardScaler
- Categorical features: OneHotEncoder
- Train-test split: 80:20, stratified
- Random state: 42
- Cross-validation: 5-fold StratifiedKFold

## Model Evaluation

| Metric | Logistic Regression | SVM |
|---|---:|---:|
| Accuracy | 88.52% | 83.61% |
| Precision | 83.87% | 80.00% |
| Recall | 92.86% | 85.71% |
| F1-score | 88.14% | 82.76% |
| Specificity | 84.85% | 81.82% |
| Balanced Accuracy | 88.85% | 83.77% |
| ROC-AUC | 96.54% | 94.26% |
| Average Precision | 96.22% | 93.82% |

The Streamlit application uses the Logistic Regression model.

## Run Locally

1. Clone the repository:
   `git clone https://github.com/sudharsan-T-code/Growfinix-Machine-Learning-Internship.git`

2. Navigate to the project:
   `cd Growfinix-Machine-Learning-Internship/Task-1-Heart-Disease-Prediction`

3. Install dependencies:
   `python -m pip install -r requirements.txt`

4. Train the models:
   `python train_model.py`

5. Launch the application:
   `python -m streamlit run app.py`

6. Open:
   `http://localhost:8501`

## Application Features
- Interactive patient information form
- Heart disease prediction using Logistic Regression
- Positive-class model score
- Model evaluation dashboard
- Logistic Regression and SVM comparison

## Disclaimer
This is an educational machine learning demonstration, not a medical diagnostic tool. Its predictions and scores are not clinically validated and must not be used to make healthcare decisions.

## Project Status
**Completed:** Model training, evaluation, local reproduction, and Streamlit application.

Public deployment is pending.
