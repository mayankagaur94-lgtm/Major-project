import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

print("JOB GUARD - TF-IDF FEATURE EXTRACTION")

# Load preprocessed dataset
data = pd.read_csv(
    "cleaned_data/preprocessed_jobs.csv"
)

# Remove records without a valid target label
data = data.dropna(subset=["fraudulent"])

# Prepare input text and target labels
X = data["cleaned_text"].fillna("")
y = data["fraudulent"].astype(int)

print("\nDataset loaded successfully")
print("Total records:", len(data))

# Split dataset into training and testing data
# Stratification preserves the class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

# Learn vocabulary from training data only
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform testing data using the same vocabulary
X_test_tfidf = vectorizer.transform(X_test)

# Create output folders
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Save numerical feature matrices
save_npz(
    "outputs/X_train_tfidf.npz",
    X_train_tfidf
)

save_npz(
    "outputs/X_test_tfidf.npz",
    X_test_tfidf
)

# Save corresponding labels
y_train.to_csv(
    "outputs/y_train.csv",
    index=False
)

y_test.to_csv(
    "outputs/y_test.csv",
    index=False
)

# Save vectorizer for future predictions
joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)

print("\nTF-IDF extraction completed!")

print("Training feature shape:", X_train_tfidf.shape)
print("Testing feature shape:", X_test_tfidf.shape)

print("\nVocabulary size:", len(vectorizer.vocabulary_))

print("\nSample extracted features:")
print(vectorizer.get_feature_names_out()[:20])

print("\nAll feature files saved successfully!")
