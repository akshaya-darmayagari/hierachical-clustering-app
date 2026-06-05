import os
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import silhouette_score

# Create models folder if it doesn't exist
os.makedirs("models", exist_ok=True)

# Load existing data from the data directory
try:
    df = pd.read_csv("data/Mall_Customers.csv")
except FileNotFoundError:
    # Fallback to lowercase naming if file system is case-sensitive
    df = pd.read_csv("data/Mall_customers.csv")

# Preprocessing: drop CustomerID, encode Gender (Female = 0, Male = 1)
df_processed = df.drop("CustomerID", axis=1)
df_processed["Gender"] = df_processed["Gender"].map({"Female": 0, "Male": 1})

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_processed)

# Automatically Select Optimal K using Silhouette Score
best_k = 2
best_score = -1

for k in range(2, 11):
    hc = AgglomerativeClustering(n_clusters=k, linkage="ward")
    labels = hc.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    if score > best_score:
        best_score = score
        best_k = k

print(f"Optimal Cluster Count Selected Automatically: K = {best_k} (Silhouette Score: {best_score:.4f})")

# Fit final Agglomerative model
final_hc = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
final_labels = final_hc.fit_predict(X_scaled)

# Train KNN Classifier as an inductive prediction proxy
proxy_model = KNeighborsClassifier(n_neighbors=1)
proxy_model.fit(X_scaled, final_labels)

# Save artifacts
joblib.dump(proxy_model, "models/hc_proxy_model.pkl", compress=3)
joblib.dump(scaler, "models/scaler.pkl", compress=3)

print("Hierarchical Clustering model and scaler artifacts saved successfully.")