# ==========================================================
# DISEASE PREDICTION SYSTEM
# ==========================================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# ==========================================================
# LOAD DATASET
# ==========================================================

DATASET_PATH = "disease_data.csv"

df = pd.read_csv(DATASET_PATH)

print("\nDataset Loaded Successfully")
print(df.head())

# ==========================================================
# HANDLE MISSING VALUES
# ==========================================================

num_cols = df.select_dtypes(include=np.number).columns

imputer = SimpleImputer(strategy="median")

df[num_cols] = imputer.fit_transform(df[num_cols])

# ==========================================================
# ENCODE CATEGORICAL FEATURES
# ==========================================================

encoders = {}

cat_cols = df.select_dtypes(include="object").columns

for col in cat_cols:

    if col != "Disease":

        encoder = LabelEncoder()

        df[col] = encoder.fit_transform(
            df[col].astype(str)
        )

        encoders[col] = encoder

# Encode target

if df["Disease"].dtype == "object":

    target_encoder = LabelEncoder()

    df["Disease"] = target_encoder.fit_transform(
        df["Disease"]
    )

# ==========================================================
# FEATURES AND TARGET
# ==========================================================

X = df.drop("Disease", axis=1)

y = df["Disease"]

print("\nFeatures:")
print(X.columns.tolist())

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================================
# MODELS
# ==========================================================

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "SVM":
        SVC(probability=True),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ),

    "XGBoost":
        XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            eval_metric='logloss'
        )
}

best_model = None
best_auc = 0

results = []

print("\n===================================")
print("TRAINING MODELS")
print("===================================")

for name, model in models.items():

    print(f"\nTraining {name} ...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred
    )

    recall = recall_score(
        y_test,
        y_pred
    )

    f1 = f1_score(
        y_test,
        y_pred
    )

    auc = roc_auc_score(
        y_test,
        y_prob
    )

    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1,
        auc
    ])

    print("\nAccuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(auc, 4))

    print("\nConfusion Matrix")

    print(
        confusion_matrix(
            y_test,
            y_pred
        )
    )

    print("\nClassification Report")

    print(
        classification_report(
            y_test,
            y_pred
        )
    )

    if auc > best_auc:

        best_auc = auc
        best_model = model

# ==========================================================
# MODEL COMPARISON
# ==========================================================

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]
)

print("\n===================================")
print("MODEL COMPARISON")
print("===================================")

print(results_df)

# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

if hasattr(best_model, "feature_importances_"):

    importance_df = pd.DataFrame({

        "Feature":
            X.columns,

        "Importance":
            best_model.feature_importances_

    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\n===================================")
    print("FEATURE IMPORTANCE")
    print("===================================")

    print(importance_df)

# ==========================================================
# SAVE MODEL
# ==========================================================

joblib.dump(
    best_model,
    "disease_prediction_model.pkl"
)

print("\nBest Model Saved")

# ==========================================================
# SAMPLE PREDICTION
# ==========================================================

print("\n===================================")
print("SAMPLE PREDICTION")
print("===================================")

sample_patient = X_test.iloc[[0]]

prediction = best_model.predict(
    sample_patient
)[0]

probability = best_model.predict_proba(
    sample_patient
)[0][1]

print("Prediction:", prediction)

print(
    "Disease Probability:",
    round(probability * 100, 2),
    "%"
)

if prediction == 1:

    print("Result: Disease Detected")

else:

    print("Result: No Disease Detected")

print("\nProject Completed Successfully")
