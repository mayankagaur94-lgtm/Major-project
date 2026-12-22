import pandas as pd

data = pd.read_csv("dataset/fake_job_postings.csv")

print("Missing values:")
print(data.isnull().sum())

print("\nDuplicate records:")
print(data.duplicated().sum())

data = data.drop_duplicates()

print("\nDuplicates removed.")

data.to_csv(
    "cleaned_data/cleaned_jobs.csv",
    index=False
)

print("\nCleaned dataset saved successfully.")
