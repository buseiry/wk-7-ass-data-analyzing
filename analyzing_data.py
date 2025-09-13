# analyzing_data_with_pandas_and_matplotlib.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# -------------------------
# TASK 1: LOAD AND EXPLORE
# -------------------------
try:
    # Load Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Pandas DataFrame
    print("Dataset loaded successfully.")
except Exception as e:
    print("Error loading dataset:", e)
    exit()

# Display first few rows
print("\nFirst 5 rows:")
print(df.head())

# Check data types and missing values
print("\nData types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())

# Clean dataset (fill missing values if any)
df = df.fillna(df.mean(numeric_only=True))

# -------------------------
# TASK 2: BASIC DATA ANALYSIS
# -------------------------
# Basic statistics
print("\nBasic statistics:")
print(df.describe())

# Group by species (target column)
grouped = df.groupby('target').mean(numeric_only=True)
print("\nMean of numerical columns by species (target):")
print(grouped)

# Rename target to species names for clarity
df['species'] = df['target'].apply(lambda x: iris.target_names[x])

# -------------------------
# TASK 3: VISUALIZATION
# -------------------------

# 1. Line chart – cumulative sepal length
plt.figure(figsize=(8,5))
df['sepal length (cm)'].cumsum().plot(kind='line')
plt.title('Cumulative Sepal Length Over Records')
plt.xlabel('Record Index')
plt.ylabel('Cumulative Sepal Length (cm)')
plt.grid()
plt.tight_layout()
plt.show()

# 2. Bar chart – average petal length per species
avg_petal_length = df.groupby('species')['petal length (cm)'].mean()
plt.figure(figsize=(8,5))
avg_petal_length.plot(kind='bar', color=['skyblue', 'salmon', 'lightgreen'])
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.tight_layout()
plt.show()

# 3. Histogram – distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df['sepal width (cm)'], bins=15, color='orange', edgecolor='black')
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# 4. Scatter plot – sepal length vs petal length
plt.figure(figsize=(8,5))
for species in df['species'].unique():
    subset = df[df['species'] == species]
    plt.scatter(subset['sepal length (cm)'], subset['petal length (cm)'], label=species)
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.tight_layout()
plt.show()

# -------------------------
# FINDINGS / OBSERVATIONS
# -------------------------
print("\nObservations:")
print("- Iris-setosa tends to have the shortest petal length.")
print("- Iris-virginica tends to have the largest petal length.")
print("- Sepal width distribution shows most values between 2.5–3.5 cm.")
print("- Scatter plot shows clear separation between species by petal length.")
