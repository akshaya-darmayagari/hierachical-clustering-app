import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch
from sklearn.cluster import AgglomerativeClustering

# Load dataset
df = pd.read_csv("data/Mall_Customers.csv")
df_processed = df.drop("CustomerID", axis=1)
df_processed["Gender"] = df_processed["Gender"].map({"Female": 0, "Male": 1})

# Load scaler & proxy
scaler = joblib.load("models/scaler.pkl")
proxy = joblib.load("models/hc_proxy_model.pkl")

X_scaled = scaler.transform(df_processed)

# Fetch current configured cluster count from proxy model
k_clusters = len(np.unique(proxy.predict(X_scaled)))

# Run Agglomerative Clustering
hc = AgglomerativeClustering(n_clusters=k_clusters, linkage="ward")
labels = hc.fit_predict(X_scaled)

# Plotting
plt.figure(figsize=(14, 6))

# Plot 1: Dendrogram
plt.subplot(1, 2, 1)
dendrogram = sch.dendrogram(sch.linkage(X_scaled, method='ward'), no_labels=True)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Euclidean Distances")

# Plot 2: Scatter Plot (Income vs Spending Score)
plt.subplot(1, 2, 2)
scatter = plt.scatter(
    df["Annual Income (k$)"], df["Spending Score (1-100)"],
    c=labels, cmap="rainbow", edgecolors='k', alpha=0.8, s=70
)
plt.title(f"Customer Clusters (K={k_clusters})")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(*scatter.legend_elements(), title="Clusters")

plt.tight_layout()
plt.show()