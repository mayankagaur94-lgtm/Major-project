import os
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("======================================")
print(" JOB GUARD - RANDOM FOREST TRAINING")
print("======================================")

# Step 1: Load TF-IDF training and testing data

print("\nLoading TF-IDF data...")

X_train = load_npz("outputs/X_train_tfidf.npz")
X_test = load_npz("outputs/X_test_tfidf.npz")

y_train = pd.read_csv("outputs/y_train.csv").squeeze("columns")
y_test = pd.read_csv("outputs/y_test.csv").squeeze("columns")

print("Training data loaded:", X_train.shape)
print("Testing data loaded:", X_test.shape)

# Step 2: Create Random Forest model

print("\nCreating Random Forest model...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Step 3: Train the model

print("\nTraining Random Forest...")
print("Please wait. Training may take some time.")

rf_model.fit(X_train, y_train)

print("Training completed successfully!")

# Step 4: Make predictions

print("\nMaking predictions...")

y_pred = rf_model.predict(X_test)

# Step 5: Evaluate model performance

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, average="weighted", zero_division=0
)

recall = recall_score(
    y_test, y_pred, average="weighted", zero_division=0
)

f1 = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

print("\n======================================")
print(" RANDOM FOREST MODEL RESULTS")
print("======================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 6: Save trained model

os.makedirs("models", exist_ok=True)

joblib.dump(
    rf_model,
    "models/random_forest_model.pkl"
)

print("\nModel saved successfully!")
print("File: models/random_forest_model.pkl")

# Step 7: Save evaluation metrics

os.makedirs("outputs", exist_ok=True)

results = pd.DataFrame({
    "Model": ["Random Forest"],
    "Accuracy": [accuracy],
    "Precision": [precision],
    "Recall": [recall],
    "F1_Score": [f1]
})

results.to_csv(
    "outputs/random_forest_results.csv",
    index=False
)

print("Results saved in outputs/random_forest_results.csv")

print("\n======================================")
print(" RANDOM FOREST TRAINING COMPLETED")
print("======================================")
