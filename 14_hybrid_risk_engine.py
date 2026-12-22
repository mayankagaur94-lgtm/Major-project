import os
import joblib
import pandas as pd

print("======================================")
print(" JOB GUARD - HYBRID RISK ENGINE")
print("======================================")

# STEP 1: LOAD MODEL

print("\nLoading ML model...")

model = joblib.load(
    "models/logistic_regression_model.pkl"
)

# STEP 2: LOAD TF-IDF VECTORIZER

print("Loading TF-IDF vectorizer...")

vectorizer = joblib.load(
    "models/tfidf_vectorizer.pkl"
)

# STEP 3: INPUT JOB DESCRIPTION

print("\nEnter job description below.")
print("Type END on a new line when finished.")

lines = []

while True:

    line = input()

    if line.strip().upper() == "END":
        break

    lines.append(line)

job_description = " ".join(lines)

if not job_description.strip():

    print("No job description entered.")

    exit()

# STEP 4: CONVERT TEXT INTO FEATURES

print("\nAnalyzing job posting...")

job_features = vectorizer.transform(
    [job_description]
)

# STEP 5: ML PREDICTION

prediction = model.predict(
    job_features
)[0]

fake_label = 1

class_index = list(
    model.classes_
).index(fake_label)

probabilities = model.predict_proba(
    job_features
)[0]

fake_probability = probabilities[
    class_index
]

ml_score = fake_probability * 100

# STEP 6: RULE-BASED RISK INDICATORS

text = job_description.lower()

risk_indicators = {

    "Registration or joining fee": [
        "registration fee",
        "joining fee",
        "processing fee",
        "pay before joining",
        "upfront payment"
    ],

    "Unrealistic salary promise": [
        "earn 50000",
        "earn 100000",
        "high income guaranteed",
        "earn lakhs",
        "huge salary"
    ],

    "Guaranteed income": [
        "guaranteed income",
        "guaranteed earnings",
        "guaranteed job",
        "100% guaranteed"
    ],

    "No experience or skills required": [
        "no experience required",
        "no skills required",
        "anyone can earn"
    ],

    "Urgent hiring pressure": [
        "urgent hiring",
        "apply immediately",
        "limited vacancies",
        "hurry up"
    ]
}

indicator_weights = {

    "Registration or joining fee": 35,

    "Unrealistic salary promise": 25,

    "Guaranteed income": 20,

    "No experience or skills required": 10,

    "Urgent hiring pressure": 10
}

detected_indicators = []

for indicator, phrases in risk_indicators.items():

    for phrase in phrases:

        if phrase in text:

            detected_indicators.append(
                indicator
            )

            break

# STEP 7: RULE SCORE

rule_score = sum(

    indicator_weights[indicator]

    for indicator in detected_indicators

)

rule_score = min(
    rule_score,
    100
)

# STEP 8: HYBRID RISK SCORE

final_risk_score = (

    0.60 * ml_score

    +

    0.40 * rule_score

)

final_risk_score = round(
    final_risk_score,
    2
)

# STEP 9: RISK CATEGORY

if final_risk_score <= 30:

    risk_category = "Low Risk"

elif final_risk_score <= 60:

    risk_category = "Medium Risk"

else:

    risk_category = "High Risk"

# STEP 10: FEATURE CONTRIBUTION EXPLANATION

feature_names = vectorizer.get_feature_names_out()

feature_values = job_features.toarray()[0]

coefficients = model.coef_[0]

contributions = feature_values * coefficients

explanation = pd.DataFrame({

    "Feature": feature_names,

    "Contribution": contributions

})

# Only features present in job description

explanation = explanation[
    feature_values > 0
]

# Sort by absolute contribution

explanation["Importance"] = (

    explanation["Contribution"].abs()

)

explanation = explanation.sort_values(

    by="Importance",

    ascending=False

)

top_features = explanation.head(10)

# STEP 11: DISPLAY FINAL REPORT

print("\n======================================")
print(" JOB GUARD - FINAL RISK REPORT")
print("======================================")

print("Predicted Class:", prediction)

print(
    "Fake Job Probability:",
    round(ml_score, 2),
    "%"
)

print(
    "Rule-Based Risk Score:",
    rule_score,
    "/100"
)

print(
    "Final Hybrid Risk Score:",
    final_risk_score,
    "/100"
)

print("Risk Category:", risk_category)

print("\nDetected Risk Indicators:")

if detected_indicators:

    for indicator in detected_indicators:

        print("-", indicator)

else:

    print("No predefined indicators detected.")

print("\nTop Model Feature Contributions:")

if not top_features.empty:

    print(

        top_features[
            ["Feature", "Contribution"]
        ].to_string(index=False)

    )

else:

    print("No known TF-IDF features detected.")

# STEP 12: SAVE REPORT

os.makedirs(
    "outputs",
    exist_ok=True
)

report = pd.DataFrame({

    "Prediction": [prediction],

    "Fake_Probability": [ml_score],

    "Rule_Score": [rule_score],

    "Hybrid_Risk_Score": [final_risk_score],

    "Risk_Category": [risk_category],

    "Detected_Indicators": [

        ", ".join(detected_indicators)

    ]

})

report.to_csv(

    "outputs/hybrid_risk_report.csv",

    index=False

)

top_features.to_csv(

    "outputs/hybrid_feature_explanation.csv",

    index=False

)

print("\nReports saved successfully!")

print(
    "outputs/hybrid_risk_report.csv"
)

print(
    "outputs/hybrid_feature_explanation.csv"
)

print("\n======================================")
print(" HYBRID ENGINE COMPLETED")
print("======================================")
