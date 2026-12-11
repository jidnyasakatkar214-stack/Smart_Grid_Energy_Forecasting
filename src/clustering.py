import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False


def run_regime_clustering(
    daily_profiles: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> dict:
    """Discover daily load regimes using K-Means, GMM, and DBSCAN with PCA/UMAP embeddings."""
    hour_cols = [f"h_{h:02d}" for h in range(24)]
    feature_cols = [c for c in hour_cols if c in daily_profiles.columns] + [
        c for c in ["daily_mean_kw", "daily_max_kw", "peak_to_mean_ratio"] if c in daily_profiles.columns
    ]

    X_raw = daily_profiles[feature_cols].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    pca = PCA(n_components=min(8, X_scaled.shape[1]), random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)
    pca_2d = PCA(n_components=2, random_state=random_state).fit_transform(X_scaled)

    if HAS_UMAP and len(X_scaled) >= 15:
        reducer = umap.UMAP(n_components=2, random_state=random_state, n_neighbors=15, min_dist=0.1)
        embedding_2d = reducer.fit_transform(X_scaled)
    else:
        embedding_2d = pca_2d

    # 1. K-Means
    kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    kmeans_labels = kmeans.fit_predict(X_scaled)

    # 2. Gaussian Mixture Model (GMM)
    gmm = GaussianMixture(n_components=n_clusters, covariance_type="full", n_init=5, random_state=random_state)
    gmm_labels = gmm.fit_predict(X_scaled)

    # 3. DBSCAN on PCA space
    dbscan = DBSCAN(eps=1.4, min_samples=6)
    dbscan_labels = dbscan.fit_predict(X_pca[:, : min(5, X_pca.shape[1])])

    metrics_rows = []
    for name, labels in [
        ("KMeans", kmeans_labels),
        ("GMM", gmm_labels),
        ("DBSCAN", dbscan_labels),
    ]:
        unique_labels = set(labels)
        valid_mask = labels != -1 if name == "DBSCAN" else np.ones(len(labels), dtype=bool)
        n_valid_clusters = len(set(labels[valid_mask]))

        if n_valid_clusters >= 2 and valid_mask.sum() > n_valid_clusters:
            sil = silhouette_score(X_scaled[valid_mask], labels[valid_mask])
            ch = calinski_harabasz_score(X_scaled[valid_mask], labels[valid_mask])
            db = davies_bouldin_score(X_scaled[valid_mask], labels[valid_mask])
        else:
            sil, ch, db = np.nan, np.nan, np.nan

        metrics_rows.append(
            {
                "algorithm": name,
                "n_clusters_found": n_valid_clusters,
                "noise_points": int((labels == -1).sum()),
                "silhouette": round(float(sil), 4) if pd.notna(sil) else np.nan,
                "calinski_harabasz": round(float(ch), 2) if pd.notna(ch) else np.nan,
                "davies_bouldin": round(float(db), 4) if pd.notna(db) else np.nan,
                "unique_labels_count": len(unique_labels),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)

    clustered_profiles = daily_profiles.copy()
    clustered_profiles["regime_kmeans"] = kmeans_labels
    clustered_profiles["regime_gmm"] = gmm_labels
    clustered_profiles["regime_dbscan"] = dbscan_labels
    clustered_profiles["dim_1"] = embedding_2d[:, 0]
    clustered_profiles["dim_2"] = embedding_2d[:, 1]

    # Map daily regime labels back to hourly timestamps
    regime_map = clustered_profiles["regime_kmeans"].to_dict()

    return {
        "profiles": clustered_profiles,
        "metrics": metrics_df,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_,
        "regime_map": regime_map,
        "scaler": scaler,
        "kmeans_model": kmeans,
        "gmm_model": gmm,
    }


def attach_regimes_to_hourly(hourly_df: pd.DataFrame, regime_map: dict) -> pd.DataFrame:
    """Attach each day's discovered load regime to every hour of that day."""
    out = hourly_df.copy()
    day_keys = out.index.normalize()
    out["load_regime"] = day_keys.map(regime_map)
    out = out.dropna(subset=["load_regime"]).copy()
    out["load_regime"] = out["load_regime"].astype(int)
    return out
