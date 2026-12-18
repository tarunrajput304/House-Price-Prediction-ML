
# ==========================================
# HOUSE PRICE PREDICTION
# DATA COLLECTION AND ANALYSIS
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing

# Step 1: Load the dataset
print("Loading California Housing Dataset...")

housing = fetch_california_housing(as_frame=True)

# Convert dataset into DataFrame
df = housing.frame.copy()

# Step 2: Display first five records
print("\nFirst Five Records:")
print(df.head())

# Step 3: Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Step 4: Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Step 5: Display dataset information
print("\nDataset Information:")
df.info()

# Step 6: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 7: Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Step 8: Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Step 9: Save dataset as CSV
df.to_csv("dataset/california_housing.csv", index=False)

print("\nDataset saved successfully!")

# Step 10: Create histograms
df.hist(figsize=(14, 10), bins=30)

plt.suptitle("California Housing Dataset - Distributions")
plt.tight_layout()

plt.savefig("graphs/histograms.png")
plt.show()

# Step 11: Create correlation heatmap
plt.figure(figsize=(12, 8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Housing Dataset Correlation Heatmap")
plt.tight_layout()

plt.savefig("graphs/correlation_heatmap.png")
plt.show()

# Step 12: House value distribution
plt.figure(figsize=(8, 5))

sns.histplot(df["MedHouseVal"], bins=40, kde=True)

plt.title("Distribution of House Prices")
plt.xlabel("Median House Value ($100,000 units)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("graphs/house_price_distribution.png")
plt.show()

print("\nDATA ANALYSIS COMPLETED SUCCESSFULLY!")
