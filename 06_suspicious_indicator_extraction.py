import pandas as pd
import re
import os

print("JOB GUARD - SUSPICIOUS INDICATOR EXTRACTION")

# Load preprocessed dataset
data = pd.read_csv(
    "cleaned_data/preprocessed_jobs.csv"
)

# Helper function to handle missing values
def get_text(row, column):
    value = row.get(column, "")
    if pd.isna(value):
        return ""
    return str(value).lower()

# Combine relevant job information
def combine_job_text(row):
    columns = [
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits"
    ]

    text = ""

    for column in columns:
        text += get_text(row, column) + " "

    return text

data["analysis_text"] = data.apply(
    combine_job_text,
    axis=1
)

# 1. Detect payment-related language
payment_pattern = (
    r"registration fee|application fee|processing fee|"
    r"pay.*fee|advance payment|deposit required|"
    r"pay to secure|upfront payment"
)

data["payment_request"] = data["analysis_text"].apply(
    lambda text: int(bool(re.search(payment_pattern, text)))
)

# 2. Detect urgency-related language
urgency_pattern = (
    r"urgent hiring|apply immediately|limited vacancies|"
    r"immediate joining|hurry up|last date today|"
    r"limited time"
)

data["urgency_indicator"] = data["analysis_text"].apply(
    lambda text: int(bool(re.search(urgency_pattern, text)))
)

# 3. Detect unusually attractive salary claims
salary_pattern = (
    r"earn huge money|earn.*instantly|"
    r"high income guaranteed|easy money|"
    r"unlimited income|guaranteed income"
)

data["attractive_salary_claim"] = data["analysis_text"].apply(
    lambda text: int(bool(re.search(salary_pattern, text)))
)

# 4. Detect vague job descriptions
data["short_description"] = data["description"].fillna("").apply(
    lambda text: int(len(str(text).strip()) < 100)
)

# 5. Missing company profile
data["missing_company_profile"] = data["company_profile"].apply(
    lambda text: int(str(text).strip() == "")
)

# 6. Missing salary information
data["missing_salary_information"] = data["salary_range"].apply(
    lambda value: int(pd.isna(value) or str(value).strip() == "")
)

# 7. Count suspicious indicators
indicator_columns = [
    "payment_request",
    "urgency_indicator",
    "attractive_salary_claim",
    "short_description",
    "missing_company_profile",
    "missing_salary_information"
]

data["indicator_count"] = data[indicator_columns].sum(axis=1)

# Save extracted indicators
os.makedirs("outputs", exist_ok=True)

data.to_csv(
    "outputs/job_suspicious_indicators.csv",
    index=False
)

# Display results
print("\nIndicator extraction completed!")

print("\nIndicator counts:")
print(data[indicator_columns].sum())

print("\nSample job indicators:")
print(data[indicator_columns].head(10))

print("\nTotal job postings:", len(data))

print("\nSaved to outputs/job_suspicious_indicators.csv")

print("\nJOB GUARD TASK COMPLETED")
