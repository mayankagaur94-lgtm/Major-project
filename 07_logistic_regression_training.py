import pandas as pd
import numpy as np
import joblib
import os

from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Create model folder if it does not exist
os.makedirs("models", exist_ok=True)

print("Loading TF-IDF features...")

X_train = load_npz("outputs/X_train_tfidf.npz")
X_test = load_npz("outputs/X_test_tfidf.npz")

y_train = pd.read_csv("outputs/y_train.csv").iloc[:, -1].values
y_test = pd.read_csv("outputs/y_test.csv").iloc[:, -1].values

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Create Logistic Regression model
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    solver="liblinear",
    random_state=42
)

print("\nTraining Logistic Regression model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Make predictions
y_pred = model.predict(X_test)

# Fraud probability scores
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
auc = roc_auc_score(y_test, y_prob)

print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {auc:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Genuine Job", "Fake Job"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save trained model
joblib.dump(model, "models/logistic_regression_model.pkl")

print("\nModel saved successfully!")
print("Location: models/logistic_regression_model.pkl")
