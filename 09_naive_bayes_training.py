import os
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("======================================")
print(" JOB GUARD - NAIVE BAYES TRAINING")
print("======================================")

# Step 1: Load TF-IDF training and testing data

print("\nLoading TF-IDF data...")

X_train = load_npz("outputs/X_train_tfidf.npz")
X_test = load_npz("outputs/X_test_tfidf.npz")

y_train = pd.read_csv("outputs/y_train.csv").squeeze("columns")
y_test = pd.read_csv("outputs/y_test.csv").squeeze("columns")

print("Training data loaded:", X_train.shape)
print("Testing data loaded:", X_test.shape)

# Step 2: Create Naive Bayes model

print("\nCreating Multinomial Naive Bayes model...")

nb_model = MultinomialNB(alpha=1.0)

# Step 3: Train the model

print("\nTraining Naive Bayes...")

nb_model.fit(X_train, y_train)

print("Training completed successfully!")

# Step 4: Make predictions

print("\nMaking predictions...")

y_pred = nb_model.predict(X_test)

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
print(" NAIVE BAYES MODEL RESULTS")
print("======================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))

# Step 6: Save trained model

os.makedirs("models", exist_ok=True)

joblib.dump(
    nb_model,
    "models/naive_bayes_model.pkl"
)

print("\nModel saved successfully!")

print("File: models/naive_bayes_model.pkl")

# Step 7: Save evaluation metrics

os.makedirs("outputs", exist_ok=True)

results = pd.DataFrame({
    "Model": ["Naive Bayes"],
    "Accuracy": [accuracy],
    "Precision": [precision],
    "Recall": [recall],
    "F1_Score": [f1]
})

results.to_csv(
    "outputs/naive_bayes_results.csv",
    index=False
)

print("\nResults saved in outputs/naive_bayes_results.csv")

print("\n======================================")
print(" NAIVE BAYES TRAINING COMPLETED")
print("======================================")