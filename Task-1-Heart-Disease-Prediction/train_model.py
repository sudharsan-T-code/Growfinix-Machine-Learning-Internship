
# GROWFINIX - TASK 1
# HEART DISEASE PREDICTION

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import sklearn
import scipy
import threadpoolctl

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score
)


BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# DATASET

print("Downloading UCI Heart Disease dataset...")

dataset = fetch_ucirepo(id=45)

X = dataset.data.features.copy()

y_raw = dataset.data.targets.copy()

y = (y_raw.iloc[:, 0].astype(int) > 0).astype(int)

y.name = "heart_disease"

assert X.shape == (303, 13)


# FEATURES

numerical_features = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

categorical_features = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]


# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# PREPROCESSING

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])


# LOGISTIC REGRESSION

logreg_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=5000,
        random_state=42
    ))
])

logreg_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100],
    "classifier__class_weight": [None, "balanced"]
}


# SVM

svm_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", SVC(random_state=42))
])

svm_grid = [
    {
        "classifier__kernel": ["linear"],
        "classifier__C": [0.1, 1, 10, 100]
    },
    {
        "classifier__kernel": ["rbf"],
        "classifier__C": [0.1, 1, 10, 100],
        "classifier__gamma": ["scale", "auto", 0.01, 0.1]
    }
]


# CROSS VALIDATION

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# TRAIN LOGISTIC REGRESSION

print("Training Logistic Regression...")

logreg_search = GridSearchCV(
    logreg_pipeline,
    logreg_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    refit=True
)

logreg_search.fit(X_train, y_train)


# TRAIN SVM

print("Training SVM...")

svm_search = GridSearchCV(
    svm_pipeline,
    svm_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    refit=True
)

svm_search.fit(X_train, y_train)


# EVALUATION

def evaluate(name, model):

    predictions = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, 1]
    else:
        scores = model.decision_function(X_test)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1-Score": f1_score(y_test, predictions),
        "Specificity": tn / (tn + fp),
        "Balanced Accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "ROC-AUC": roc_auc_score(y_test, scores),
        "Average Precision": average_precision_score(
            y_test, scores
        )
    }


results = pd.DataFrame([
    evaluate("Logistic Regression", logreg_search.best_estimator_),
    evaluate("SVM", svm_search.best_estimator_)
])

print("\nBEST PARAMETERS")

print("Logistic Regression:", logreg_search.best_params_)
print("SVM:", svm_search.best_params_)

print("\nCROSS VALIDATION ROC-AUC")

print("Logistic Regression:", logreg_search.best_score_)
print("SVM:", svm_search.best_score_)

print("\nMODEL EVALUATION")

print(results.to_string(index=False))


# SAVE FINAL MODEL

final_model = logreg_search.best_estimator_

model_path = MODEL_DIR / "heart_disease_pipeline_py312.joblib"

joblib.dump(final_model, model_path, compress=3)


# SAVE RESULTS

results.to_csv(
    RESULTS_DIR / "model_evaluation_py312.csv",
    index=False
)


# SAVE CROSS VALIDATION RESULTS

cv_results = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Best Parameters": str(logreg_search.best_params_),
        "Best CV ROC-AUC": logreg_search.best_score_
    },
    {
        "Model": "SVM",
        "Best Parameters": str(svm_search.best_params_),
        "Best CV ROC-AUC": svm_search.best_score_
    }
])

cv_results.to_csv(
    RESULTS_DIR / "cross_validation_py312.csv",
    index=False
)


# SAVE METADATA

metadata = {
    "project": "Heart Disease Prediction",
    "dataset": "UCI Heart Disease",
    "model": "Logistic Regression",
    "python": sys.version.split()[0],
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scikit_learn": sklearn.__version__,
    "scipy": scipy.__version__,
    "joblib": joblib.__version__,
    "threadpoolctl": threadpoolctl.__version__,
    "best_parameters": logreg_search.best_params_,
    "cross_validation_roc_auc": float(logreg_search.best_score_),
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "processed_features": len(
        final_model.named_steps[
            "preprocessor"
        ].get_feature_names_out()
    )
}

with open(
    RESULTS_DIR / "model_metadata_py312.json",
    "w"
) as f:
    json.dump(metadata, f, indent=4)


print("\n========================================")
print("LOCAL TRAINING COMPLETED SUCCESSFULLY")
print("========================================")

print("Model:", model_path)
print("Evaluation:", RESULTS_DIR / "model_evaluation_py312.csv")
print("Metadata:", RESULTS_DIR / "model_metadata_py312.json")
