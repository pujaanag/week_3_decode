# ============================================
# DATA SCIENCE PROJECT 3
# CUSTOMER SEGMENTATION
# PCA + K-MEANS CLUSTERING
# ============================================

# STEP 1: Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ============================================
# STEP 2: Load our CSV file
# ============================================

import pandas as pd

df = pd.read_csv("credit_card.csv")

print(df.head())
print(df.shape)
print(df.columns)

print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)


# ============================================
# STEP 3: Check missing values
# ============================================

print("\nMissing Values:")
print(df.isnull().sum())


# ============================================
# STEP 4: Remove Customer ID
# ============================================

X = df.drop("Customer_ID", axis=1)

print("\nFeatures used for clustering:")
print(X.columns)


# ============================================
# STEP 5: Standardize the data
# ============================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nData standardized successfully.")


# ============================================
# STEP 6: Apply PCA
# Reduce 20+ columns into 3 dimensions
# ============================================

pca = PCA(n_components=3)

X_pca = pca.fit_transform(X_scaled)

print("\nPCA completed.")

print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal variance explained:")
print(sum(pca.explained_variance_ratio_))


# ============================================
# STEP 7: Elbow Method
# Find suitable number of clusters
# ============================================

inertia = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    inertia.append(kmeans.inertia_)


# Plot Elbow graph

plt.figure(figsize=(8, 5))

plt.plot(
    range(2, 9),
    inertia,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")

plt.show()


# ============================================
# STEP 8: Silhouette Score
# ============================================

silhouette_scores = {}

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)

    silhouette_scores[k] = score

    print(
        "K =", k,
        "Silhouette Score =", round(score, 3)
    )


# Find best K

best_k = max(
    silhouette_scores,
    key=silhouette_scores.get
)

print("\nBest number of clusters:", best_k)


# ============================================
# STEP 9: Apply final K-Means
# ============================================

kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

print("\nCluster assigned successfully.")

print(df[["Customer_ID", "Cluster"]].head(10))


# ============================================
# STEP 10: PCA Visualization
# ============================================

plt.figure(figsize=(8, 6))

for cluster in sorted(df["Cluster"].unique()):

    cluster_data = X_pca[df["Cluster"] == cluster]

    plt.scatter(
        cluster_data[:, 0],
        cluster_data[:, 1],
        label="Cluster " + str(cluster)
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title("Customer Segmentation using PCA + K-Means")

plt.legend()

plt.show()


# ============================================
# STEP 11: Analyze each cluster
# ============================================

cluster_summary = df.groupby("Cluster").agg({

    "Age": "mean",
    "Annual_Income": "mean",
    "Spending_Score": "mean",
    "Purchase_Frequency": "mean",
    "Avg_Order_Value": "mean",
    "Website_Visits": "mean",
    "Loyalty_Points": "mean",
    "Satisfaction_Score": "mean"

})

print("\nCluster Summary:")
print(cluster_summary.round(2))


# ============================================
# STEP 12: Customer Personas
# ============================================

for cluster in sorted(df["Cluster"].unique()):

    data = cluster_summary.loc[cluster]

    print("\n================================")
    print("CUSTOMER PERSONA - CLUSTER", cluster)
    print("================================")

    print("Average Age:",
          round(data["Age"], 2))

    print("Average Income:",
          round(data["Annual_Income"], 2))

    print("Spending Score:",
          round(data["Spending_Score"], 2))

    print("Purchase Frequency:",
          round(data["Purchase_Frequency"], 2))

    print("Average Order Value:",
          round(data["Avg_Order_Value"], 2))

    print("Loyalty Points:",
          round(data["Loyalty_Points"], 2))


# ============================================
# STEP 13: Save final dataset
# ============================================

df.to_csv(
    "customer_segmentation_results.csv",
    index=False
)

print("\nFinal dataset saved successfully!")


# ============================================
# STEP 14: Save cluster summary
# ============================================

cluster_summary.to_csv(
    "customer_cluster_summary.csv"
)

print("Cluster summary saved successfully!")