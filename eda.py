import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load dataset
df = pd.read_csv("data/Mall_Customers.csv")

# 2. General Information
print("--- Dataset Shape ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n")

print("--- Descriptive Statistics ---")
print(df.describe())
print("\n")

# 3. Visualizations
plt.style.use('ggplot')
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Age vs Spending Score
sns.scatterplot(data=df, x="Age", y="Spending Score (1-100)", hue="Gender", ax=axes[0], palette="magma", s=60)
axes[0].set_title("Age vs Spending Score")

# Plot 2: Income vs Spending Score
sns.scatterplot(data=df, x="Annual Income (k$)", y="Spending Score (1-100)", hue="Gender", ax=axes[1], palette="magma", s=60)
axes[1].set_title("Annual Income vs Spending Score")

# Plot 3: Gender Distribution
df["Gender"].value_counts().plot(kind="pie", autopct="%.1f%%", colors=["lightpink", "lightblue"], ax=axes[2], startangle=90)
axes[2].set_title("Gender Distribution")
axes[2].set_ylabel("")

plt.tight_layout()
plt.show()