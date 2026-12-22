import pandas as pd
import numpy as np

print("================================")
print(" JOB GUARD - FAKE JOB DETECTION ")
print("================================")

data = pd.read_csv("dataset/fake_job_postings.csv")

print("\nDataset loaded successfully!")

print("\nDataset shape:")
print(data.shape)

print("\nFirst five job postings:")
print(data.head())

print("\nDataset columns:")
print(data.columns)

print("\nDataset information:")
data.info()

print("\nDataset statistics:")
print(data.describe())

print("\nNumber of real and fake jobs:")
print(data["fraudulent"].value_counts())
