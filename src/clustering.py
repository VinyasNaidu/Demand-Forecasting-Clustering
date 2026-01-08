"""
Clustering Module
=================
Customer segmentation using RFM analysis and K-Means clustering.
Product clustering using purchase patterns.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.config import CLEANED_DATA_FILE, FIGURES_DIR, MODELS_DIR, create_directories


def load_data() -> pd.DataFrame:
    """Load cleaned data."""
    df = pd.read_csv(CLEANED_DATA_FILE)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['Date'] = pd.to_datetime(df['Date'])
    return df


def create_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create RFM (Recency, Frequency, Monetary) features for each customer.
    """
    print("Creating RFM features...")
    
    # Reference date (day after last transaction)
    reference_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
    
    # Calculate RFM
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,  # Recency
        'InvoiceNo': 'nunique',  # Frequency
        'TotalAmount': 'sum'  # Monetary
    }).reset_index()
    
    rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']
    
    print(f"✅ RFM created for {len(rfm):,} customers")
    print(f"   Recency: {rfm['Recency'].min()} - {rfm['Recency'].max()} days")
    print(f"   Frequency: {rfm['Frequency'].min()} - {rfm['Frequency'].max()} orders")
    print(f"   Monetary: £{rfm['Monetary'].min():,.2f} - £{rfm['Monetary'].max():,.2f}")
    
    return rfm


def scale_features(rfm: pd.DataFrame) -> tuple:
    """Scale RFM features for clustering."""
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])
    return rfm_scaled, scaler


def find_optimal_clusters(rfm_scaled: np.ndarray, max_k: int = 10) -> None:
    """Plot elbow curve to find optimal number of clusters."""
    print("\nFinding optimal clusters (Elbow Method)...")
    
    inertias = []
    K = range(2, max_k + 1)
    
    for k in K:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(rfm_scaled)
        inertias.append(kmeans.inertia_)
    
    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(K, inertias, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method for Optimal k')
    plt.xticks(K)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'elbow_curve.png', dpi=150)
    plt.close()
    print(f"✅ Saved: {FIGURES_DIR / 'elbow_curve.png'}")


def perform_kmeans(rfm: pd.DataFrame, rfm_scaled: np.ndarray, n_clusters: int = 4) -> pd.DataFrame:
    """Perform K-Means clustering."""
    print(f"\nPerforming K-Means with {n_clusters} clusters...")
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)
    
    # Cluster summary
    cluster_summary = rfm.groupby('Cluster').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean',
        'CustomerID': 'count'
    }).round(2)
    cluster_summary.columns = ['Avg_Recency', 'Avg_Frequency', 'Avg_Monetary', 'Customer_Count']
    
    print("\n📊 Cluster Summary:")
    print(cluster_summary)
    
    return rfm, kmeans


def label_clusters(rfm: pd.DataFrame) -> pd.DataFrame:
    """Assign meaningful labels to clusters based on RFM values."""
    
    # Calculate cluster means
    cluster_means = rfm.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean()
    
    # Rank clusters
    cluster_means['R_Rank'] = cluster_means['Recency'].rank(ascending=True)  # Lower recency = better
    cluster_means['F_Rank'] = cluster_means['Frequency'].rank(ascending=False)  # Higher frequency = better
    cluster_means['M_Rank'] = cluster_means['Monetary'].rank(ascending=False)  # Higher monetary = better
    cluster_means['Total_Rank'] = cluster_means['R_Rank'] + cluster_means['F_Rank'] + cluster_means['M_Rank']
    
    # Sort by total rank (lower = better customer)
    cluster_means = cluster_means.sort_values('Total_Rank')
    
    # Assign labels
    labels = ['Champions', 'Loyal Customers', 'Potential Loyalists', 'At Risk']
    label_map = {cluster: labels[i] for i, cluster in enumerate(cluster_means.index)}
    
    rfm['Segment'] = rfm['Cluster'].map(label_map)
    
    print("\n📊 Customer Segments:")
    print(rfm['Segment'].value_counts())
    
    return rfm


def plot_clusters(rfm: pd.DataFrame) -> None:
    """Visualize customer clusters."""
    
    # 1. Scatter plot: Frequency vs Monetary
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    
    for cluster in rfm['Cluster'].unique():
        mask = rfm['Cluster'] == cluster
        segment = rfm.loc[mask, 'Segment'].iloc[0]
        axes[0].scatter(
            rfm.loc[mask, 'Frequency'],
            rfm.loc[mask, 'Monetary'],
            c=colors[cluster % len(colors)],
            label=segment,
            alpha=0.6,
            s=30
        )
    
    axes[0].set_xlabel('Frequency (Number of Orders)')
    axes[0].set_ylabel('Monetary (Total Spend £)')
    axes[0].set_title('Customer Segments: Frequency vs Monetary')
    axes[0].legend()
    
    # 2. Scatter plot: Recency vs Monetary
    for cluster in rfm['Cluster'].unique():
        mask = rfm['Cluster'] == cluster
        segment = rfm.loc[mask, 'Segment'].iloc[0]
        axes[1].scatter(
            rfm.loc[mask, 'Recency'],
            rfm.loc[mask, 'Monetary'],
            c=colors[cluster % len(colors)],
            label=segment,
            alpha=0.6,
            s=30
        )
    
    axes[1].set_xlabel('Recency (Days Since Last Purchase)')
    axes[1].set_ylabel('Monetary (Total Spend £)')
    axes[1].set_title('Customer Segments: Recency vs Monetary')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'customer_clusters.png', dpi=150)
    plt.close()
    print(f"✅ Saved: {FIGURES_DIR / 'customer_clusters.png'}")
    
    # 3. Segment distribution
    plt.figure(figsize=(10, 5))
    segment_counts = rfm['Segment'].value_counts()
    plt.bar(segment_counts.index, segment_counts.values, color=colors, edgecolor='black')
    plt.xlabel('Customer Segment')
    plt.ylabel('Number of Customers')
    plt.title('Customer Segment Distribution')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'segment_distribution.png', dpi=150)
    plt.close()
    print(f"✅ Saved: {FIGURES_DIR / 'segment_distribution.png'}")


def run_customer_clustering(n_clusters: int = 4) -> pd.DataFrame:
    """
    Main function: Run complete customer clustering pipeline.
    """
    create_directories()
    
    # Load data
    df = load_data()
    
    # Create RFM
    rfm = create_rfm(df)
    
    # Scale features
    rfm_scaled, scaler = scale_features(rfm)
    
    # Find optimal clusters (saves elbow plot)
    find_optimal_clusters(rfm_scaled)
    
    # Perform clustering
    rfm, kmeans = perform_kmeans(rfm, rfm_scaled, n_clusters)
    
    # Label clusters
    rfm = label_clusters(rfm)
    
    # Visualize
    plot_clusters(rfm)
    
    # Save results
    rfm.to_csv(FIGURES_DIR.parent / 'rfm_segments.csv', index=False)
    print(f"\n✅ Saved: rfm_segments.csv")
    
    return rfm


# =============================================================================
# RUN DIRECTLY
# =============================================================================
if __name__ == "__main__":
    rfm = run_customer_clustering(n_clusters=4)
    print(f"\n🎉 Customer clustering complete!")
    print(f"   Total customers segmented: {len(rfm):,}")