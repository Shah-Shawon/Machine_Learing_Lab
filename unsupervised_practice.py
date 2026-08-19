import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import(
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.decomposition import PCA

from scipy.optimize import linear_sum_assignment
from scipy.cluster.hierarchy import linkage,dendrogram

X,y_true = make_blobs(
    n_samples=1000,
    centers=[
        [-4, 0],
        [0, 1],
        [4, 0]
    ],
    cluster_std=[1.0, 2.8, 1.2],
    random_state=42
)

df = pd.DataFrame(X,columns=["feature_1","feature_2"])
df["True_label"] = y_true

# print(df.head(10))

X_scaled = StandardScaler().fit_transform(X)

# print(X_scaled)


pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# plt.scatter(X_pca[:,0],X_pca[:,1],c = y_true)
# plt.title("PCA")
# plt.xlabel("pc1")
# plt.ylabel("pc2")
# plt.show()

# plt.scatter(df["feature_1"],df["feature_2"],c = y_true)
# plt.title("Original Clusters")
# plt.xlabel("feature_1")
# plt.ylabel("feature_2")
# plt.show()

inertia_values = []

k_range = range(2,11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42,n_init=10)
    kmeans.fit(X_scaled)
    inertia_values.append(kmeans.inertia_)

plt.plot(k_range, inertia_values, marker="o")
plt.title("Elbow plot")
plt.xlabel("Number of clusters")
plt.ylabel("inertia")
plt.show()

silhoette_values = []

for k in k_range:
    kmeans = KMeans(n_clusters=k,random_state=42,n_init=10)
    kmeans_label = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled,kmeans_label)
    silhoette_values.append(score)

plt.plot(k_range, silhoette_values, marker = "o")
plt.title("Silhoutte curve")
plt.xlabel("Number of clusters")
plt.ylabel("Silhouette score")
plt.show()

kmeans = KMeans(n_clusters=3,random_state=42,n_init=10)
kmeans_label = kmeans.fit_predict(X_scaled)

df["KMeans_Label"] = kmeans_label

# plt.scatter(df["feature_1"],df["feature_2"],c = kmeans_label)
# plt.title("KMeans Clusters")
# plt.xlabel("feature_1")
# plt.ylabel("feature_2")
# plt.show()

linked = linkage(X_scaled,method="ward")
dendrogram(linked)
plt.show()

hierarcy = AgglomerativeClustering(n_clusters=3,linkage="ward")
hierarchical_label = hierarcy.fit_predict(X_scaled)

df["Hierarchical_Label"] = hierarchical_label

# plt.scatter(df["feature_1"],df["feature_2"],c = hierarchical_label)
# plt.title("Hierarchical Clustering")
# plt.xlabel("feature_1")
# plt.ylabel("feature_2")
# plt.show()

dbscan = DBSCAN(eps=0.4,min_samples=5)
dbscan_label = dbscan.fit_predict(X_scaled)

df["DBSCAN_Label"] = dbscan_label

# plt.scatter(df["feature_1"],df["feature_2"],c = dbscan_label)
# plt.title("DBSCAN Clustering")
# plt.xlabel("feature_1")
# plt.ylabel("feature_2")
# plt.show()

aic_values = []
bic_values = []

for k in k_range:
    gmm = GaussianMixture(n_components=k,random_state=42,n_init=10)
    gmm.fit(X_scaled)

    aic_values.append(gmm.aic(X_scaled))
    bic_values.append(gmm.bic(X_scaled))

plt.plot(k_range,aic_values,marker="o")
plt.plot(k_range,bic_values,marker = "o",label = "bic")
plt.show()

gmm = GaussianMixture(n_components=3,random_state=42,n_init=10)
gmm_label = gmm.fit_predict(X_scaled)

df["GMM_Label"] = gmm_label

# plt.scatter(df["feature_1"],df["feature_2"],c = gmm_label)
# plt.title("Original Clusters")
# plt.xlabel("feature_1")
# plt.ylabel("feature_2")
# plt.show()

def clustering_accuracy(y_true,y_pred):
    cm = confusion_matrix(y_true, y_pred)

    row_ind, col_ind = linear_sum_assignment(-cm)

    accuracy = cm[row_ind, col_ind].sum()/cm.sum()

    return accuracy

result = pd.DataFrame({
    "Model":["KMeans", "DBSCAN","Hierarchical_Clustering", "GMM"],

    "ARI": [
        adjusted_rand_score(y_true,kmeans_label),
        adjusted_rand_score(y_true,dbscan_label),
        adjusted_rand_score(y_true,hierarchical_label),
        adjusted_rand_score(y_true,gmm_label)
    ],

    "NMI": [
        normalized_mutual_info_score(y_true,kmeans_label),
        normalized_mutual_info_score(y_true, dbscan_label),
        normalized_mutual_info_score(y_true, hierarchical_label),
        normalized_mutual_info_score(y_true, gmm_label)
    ],
    "Silhouette": [
        silhouette_score(X_scaled, kmeans_label),
        silhouette_score(X_scaled, dbscan_label),
        silhouette_score(X_scaled, hierarchical_label),
        silhouette_score(X_scaled, gmm_label)
    ],
    "Accuracy":[
        clustering_accuracy(y_true,kmeans_label),
        clustering_accuracy(y_true,dbscan_label),
        clustering_accuracy(y_true,hierarchical_label),
        clustering_accuracy(y_true, gmm_label)
    ]
})

print(result)
result.plot(
    x = "Model",
    kind="bar"
)
plt.show()