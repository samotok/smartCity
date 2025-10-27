import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

def clusterCitizenLifestyles(data, numClusters=4):
    """Perform KMeans clustering on citizen lifestyle data."""
    features = ['durationMinutes', 'energyConsumedKWh', 'CO2Emissions']
    existingFeatures = [f for f in features if f in data.columns]

    if len(existingFeatures) < 2:
        raise ValueError("Not enough numerical features available for clustering.")

    # Prepare data
    dataCluster = data[existingFeatures].dropna()
    scaler = StandardScaler()
    dataScaled = scaler.fit_transform(dataCluster)

    # Run KMeans
    kmeans = KMeans(n_clusters=numClusters, random_state=42)
    clusterLabels = kmeans.fit_predict(dataScaled)

    # Assign cluster labels back to dataset
    data.loc[dataCluster.index, 'cluster'] = clusterLabels

    # Dimensionality reduction for visualization
    pca = PCA(n_components=2)
    reducedData = pca.fit_transform(dataScaled)

    plt.figure(figsize=(8, 6))
    plt.scatter(reducedData[:, 0], reducedData[:, 1], c=clusterLabels, cmap='viridis', alpha=0.6)
    plt.title('Citizen Lifestyle Clusters (PCA)')
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.tight_layout()
    plt.savefig('data/results/cluster_visualization.png')
    plt.show()

    # Cluster summary
    clusterSummary = data.groupby('cluster')[existingFeatures].mean().round(2)
    clusterSummary.to_csv('data/results/cluster_summary.csv')
    print("\n📊 Cluster Summary:")
    print(clusterSummary)

    return data, clusterSummary


if __name__ == "__main__":
    cleanedPath = "data/cleaned/smart_city_citizen_activity_cleaned.csv"
    data = pd.read_csv(cleanedPath)
    data, summary = clusterCitizenLifestyles(data, numClusters=4)
