import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("======================================")
print(" JOB GUARD - MODEL COMPARISON")
print("======================================")

# Step 1: Load test data

print("\nLoading test data...")

X_test = load_npz("outputs/X_test_tfidf.npz")

y_test = pd.read_csv(
    "outputs/y_test.csv"
).squeeze("columns")

print("Test data loaded successfully!")

# Step 2: Evaluate Logistic Regression

print("\nEvaluating Logistic Regression...")

lr_model = joblib.load(
    "models/logistic_regression_model.pkl"
)

lr_pred = lr_model.predict(X_test)

lr_results = pd.DataFrame({
    "Model": ["Logistic Regression"],
    "Accuracy": [
        accuracy_score(y_test, lr_pred)
    ],
    "Precision": [
        precision_score(
            y_test, lr_pred,
            average="weighted",
            zero_division=0
        )
    ],
    "Recall": [
        recall_score(
            y_test, lr_pred,
            average="weighted",
            zero_division=0
        )
    ],
    "F1_Score": [
        f1_score(
            y_test, lr_pred,
            average="weighted",
            zero_division=0
        )
    ]
})

# Step 3: Load results of other models

print("\nLoading Random Forest results...")

rf_results = pd.read_csv(
    "outputs/random_forest_results.csv"
)

print("Loading Naive Bayes results...")

nb_results = pd.read_csv(
    "outputs/naive_bayes_results.csv"
)

print("Loading Linear SVM results...")

svm_results = pd.read_csv(
    "outputs/linear_svm_results.csv"
)

# Step 4: Combine all results

print("\nCombining model results...")

comparison = pd.concat(
    [
        lr_results,
        rf_results,
        nb_results,
        svm_results
    ],
    ignore_index=True
)

# Step 5: Display comparison table

print("\n======================================")
print(" FINAL MODEL COMPARISON")
print("======================================")

print(
    comparison.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1_Score": "{:.4f}".format
        }
    )
)

# Step 6: Save comparison table

os.makedirs("outputs", exist_ok=True)

comparison.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nComparison table saved!")

# Step 7: Find best model using F1-score

best_model = comparison.loc[
    comparison["F1_Score"].idxmax()
]

print("\n======================================")
print(" BEST MODEL SELECTION")
print("======================================")

print("Best Model:", best_model["Model"])

print(
    "Best F1 Score:",
    round(best_model["F1_Score"], 4)
)

print(
    "Best Accuracy:",
    round(best_model["Accuracy"], 4)
)

# Step 8: Generate comparison graph

print("\nGenerating comparison graph...")

comparison.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1_Score"]
].plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Job Guard - ML Model Performance Comparison")

plt.ylabel("Score")

plt.xlabel("Machine Learning Models")

plt.ylim(0, 1)

plt.xticks(rotation=20)

plt.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    "outputs/model_comparison_graph.png",
    dpi=300
)

plt.show()

print("\nGraph saved successfully!")

print(
    "File: outputs/model_comparison_graph.png"
)

print("\n======================================")
print(" MODEL COMPARISON COMPLETED")
print("======================================")
