import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("cleaned_data/cleaned_jobs.csv")

data["fraudulent"].value_counts().plot(
    kind="bar",
    title="Real vs Fake Job Postings"
)

plt.xlabel("Job Type (0=Real, 1=Fake)")
plt.ylabel("Number of Postings")

plt.savefig("outputs/job_distribution.png")

plt.show()
