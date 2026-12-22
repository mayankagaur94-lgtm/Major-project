import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

print("======================================")
print(" JOB GUARD - SHAP EXPLAINABILITY")
print("======================================")

# Step 1: Load trained Logistic Regression model

print("\nLoading trained model...")

model = joblib.load(
    "models/logistic_regression_model.pkl"
)

# Step 2: Load TF-IDF vectorizer

print("\nLoading TF-IDF vectorizer...")

vectorizer = joblib.load(
    "models/tfidf_vectorizer.pkl"
)

# Step 3: Load training data

print("\nLoading training data...")

X_train = load_npz(
    "outputs/X_train_tfidf.npz"
)

# Use a small background sample for SHAP

background = X_train[:100]

print("Training data loaded!")

# Step 4: Enter a job description

job_description = """
Work from home data entry job.
Earn 50000 per month.
Registration fee required before joining.
No experience required.
"""

# Step 5: Convert text into TF-IDF features

print("\nConverting job description into features...")

job_features = vectorizer.transform(
    [job_description]
)

# Step 6: Make prediction

prediction = model.predict(job_features)[0]

print("\n======================================")
print(" JOB PREDICTION")
print("======================================")

print("Predicted class:", prediction)

if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(job_features)[0]

    print("\nPrediction probabilities:")

    for label, probability in zip(
        model.classes_, probabilities
    ):
        print(
            f"Class {label}: {probability * 100:.2f}%"
        )

# Step 7: Initialize SHAP explainer

print("\nInitializing SHAP explainer...")
print("Please wait...")

explainer = shap.LinearExplainer(
    model,
    background
)

# Step 8: Calculate SHAP values

print("\nCalculating SHAP values...")

shap_values = explainer.shap_values(
    job_features
)

# Step 9: Handle SHAP output format

if isinstance(shap_values, list):
    shap_values = shap_values[-1]

if len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, -1]

shap_values = shap_values[0]

# Step 10: Get feature names

feature_names = vectorizer.get_feature_names_out()

# Step 11: Create explanation table

explanation = pd.DataFrame({
    "Feature": feature_names,
    "SHAP_Value": shap_values
})

# Remove features that are not present in the job text

explanation = explanation[
    job_features.toarray()[0] > 0
]

# Sort by contribution magnitude

explanation["Importance"] = (
    explanation["SHAP_Value"].abs()
)

explanation = explanation.sort_values(
    by="Importance",
    ascending=False
)

# Show top 15 contributing words

top_features = explanation.head(15)

print("\n======================================")
print(" TOP CONTRIBUTING WORDS")
print("======================================")

print(
    top_features[
        ["Feature", "SHAP_Value"]
    ].to_string(index=False)
)

# Step 12: Save explanation results

os.makedirs("outputs", exist_ok=True)

top_features.to_csv(
    "outputs/shap_explanation.csv",
    index=False
)

print("\nExplanation saved successfully!")

# Step 13: Generate explanation graph

print("\nGenerating SHAP graph...")

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["SHAP_Value"]
)

plt.axvline(
    x=0,
    color="black",
    linestyle="--"
)

plt.xlabel("SHAP Contribution")

plt.ylabel("Words / Features")

plt.title(
    "Job Guard - SHAP Prediction Explanation"
)

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "outputs/shap_explanation_graph.png",
    dpi=300
)

plt.show()

print("\nGraph saved successfully!")

print(
    "File: outputs/shap_explanation_graph.png"
)

print("\n======================================")
print(" SHAP EXPLAINABILITY COMPLETED")
print("======================================")
