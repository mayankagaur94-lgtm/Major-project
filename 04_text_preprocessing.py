import pandas as pd
import re
import html

print("JOB GUARD - TEXT PREPROCESSING STARTED")

# Load cleaned dataset
data = pd.read_csv("cleaned_data/cleaned_jobs.csv")

# Text columns used for analyzing job postings
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

# Handle missing values
for column in text_columns:
    if column in data.columns:
        data[column] = data[column].fillna("")

# Combine job information into one text field
def combine_text(row):
    text = ""

    for column in text_columns:
        if column in data.columns:
            text += str(row[column]) + " "

    return text

data["combined_text"] = data.apply(combine_text, axis=1)

# Clean text
def clean_text(text):

    text = html.unescape(str(text))

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Replace URLs with a marker
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " URL ",
        text
    )

    # Remove special characters but keep numbers
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()

# Apply cleaning
data["cleaned_text"] = data["combined_text"].apply(clean_text)

# Save processed dataset
data.to_csv(
    "cleaned_data/preprocessed_jobs.csv",
    index=False
)

print("\nText preprocessing completed!")

print("\nOriginal text:")
print(data["combined_text"].iloc[0][:300])

print("\nCleaned text:")
print(data["cleaned_text"].iloc[0][:300])

print("\nProcessed dataset saved successfully!")

print("\nJOB GUARD - TASK COMPLETED")
