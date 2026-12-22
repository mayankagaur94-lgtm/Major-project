import os
import joblib
import pandas as pd

print("======================================")
print(" JOB GUARD - RISK SCORE ANALYSIS")
print("======================================")

# Step 1: Load Logistic Regression model

print("\nLoading ML model...")

model = joblib.load(
    "models/logistic_regression_model.pkl"
)

# Step 2: Load TF-IDF vectorizer

print("\nLoading TF-IDF vectorizer...")

vectorizer = joblib.load(
    "models/tfidf_vectorizer.pkl"
)

# Step 3: Enter job posting

job_description = """
Work from home data entry job.
Earn 50000 per month.
Registration fee required before joining.
No experience required.
Guaranteed income.
"""

print("\nAnalyzing job description...")

# Step 4: Convert text into features

job_features = vectorizer.transform(
    [job_description]
)

# Step 5: Predict job class

prediction = model.predict(job_features)[0]

print("\nPredicted class:", prediction)

# IMPORTANT:
# This assumes label 1 represents Fake Job.
# Change fake_label to 0 if your dataset uses 0 for Fake.

fake_label = 1

# Step 6: Calculate fake job probability

if hasattr(model, "predict_proba"):

    probabilities = model.predict_proba(
        job_features
    )[0]

    class_index = list(
        model.classes_
    ).index(fake_label)

    fake_probability = probabilities[
        class_index
    ]

    ml_score = fake_probability * 100

else:

    raise ValueError(
        "This model does not support predict_proba."
    )

print("\nML Fake Job Probability:", round(ml_score, 2))

# Step 7: Detect suspicious indicators

text = job_description.lower()

risk_indicators = {
    "registration fee": [
        "registration fee",
        "joining fee",
        "processing fee",
        "pay before joining",
        "upfront payment"
    ],

    "unrealistic salary": [
        "earn 50000",
        "earn 100000",
        "high income guaranteed",
        "earn lakhs",
        "huge salary"
    ],

    "guaranteed income": [
        "guaranteed income",
        "guaranteed earnings",
        "guaranteed job",
        "100% guaranteed"
    ],

    "no experience promise": [
        "no experience required",
        "no skills required",
        "anyone can earn"
    ],

    "urgent hiring": [
        "urgent hiring",
        "apply immediately",
        "limited vacancies",
        "hurry up"
    ]
}

detected_indicators = []

for indicator, phrases in risk_indicators.items():

    for phrase in phrases:

        if phrase in text:

            detected_indicators.append(
                indicator
            )

            break

# Step 8: Calculate rule-based score

indicator_weights = {
    "registration fee": 35,
    "unrealistic salary": 25,
    "guaranteed income": 20,
    "no experience promise": 10,
    "urgent hiring": 10
}

rule_score = sum(
    indicator_weights[indicator]
    for indicator in detected_indicators
)

# Maximum score is 100

rule_score = min(rule_score, 100)

# Step 9: Combine ML and rule scores

final_risk_score = (
    0.60 * ml_score
    +
    0.40 * rule_score
)

final_risk_score = round(
    final_risk_score, 2
)

# Step 10: Risk category

if final_risk_score <= 30:

    risk_category = "Low Risk"

elif final_risk_score <= 60:

    risk_category = "Medium Risk"

else:

    risk_category = "High Risk"

# Step 11: Display final result

print("\n======================================")
print(" FINAL JOB SCAM RISK REPORT")
print("======================================")

print("Prediction:", prediction)

print(
    "Fake Job Probability:",
    round(ml_score, 2), "%"
)

print("Rule-Based Score:", rule_score)

print(
    "Final Risk Score:",
    final_risk_score,
    "/100"
)

print("Risk Category:", risk_category)

print("\nSuspicious Indicators:")

if detected_indicators:

    for indicator in detected_indicators:

        print("-", indicator)

else:

    print("No listed suspicious indicators found.")

# Step 12: Save risk report

os.makedirs("outputs", exist_ok=True)

report = pd.DataFrame({
    "Prediction": [prediction],
    "Fake_Probability": [ml_score],
    "Rule_Score": [rule_score],
    "Final_Risk_Score": [final_risk_score],
    "Risk_Category": [risk_category],
    "Detected_Indicators": [
        ", ".join(detected_indicators)
    ]
})

report.to_csv(
    "outputs/job_risk_report.csv",
    index=False
)

print("\nRisk report saved successfully!")

print(
    "File: outputs/job_risk_report.csv"
)

print("\n======================================")
print(" RISK ANALYSIS COMPLETED")
print("======================================")
