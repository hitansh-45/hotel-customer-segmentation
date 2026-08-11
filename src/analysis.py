"""RFM scoring and k-means clustering for hotel guest segmentation."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def load_data(data_dir):
    df = pd.read_csv(data_dir / "bookings_with_guests.csv", parse_dates=["checkin_date"])
    return df[df["cancellation_status"] == "Confirmed"].copy()


def build_rfm_table(confirmed: pd.DataFrame, reference_date: pd.Timestamp = None) -> pd.DataFrame:
    """One row per guest: Recency (days since last stay), Frequency (booking
    count), Monetary (total revenue) -- the three classic RFM dimensions."""
    reference_date = reference_date or confirmed["checkin_date"].max() + pd.Timedelta(days=1)

    rfm = confirmed.groupby("guest_id").agg(
        recency=("checkin_date", lambda x: (reference_date - x.max()).days),
        frequency=("checkin_date", "count"),
        monetary=("total_revenue", "sum"),
    )
    return rfm


def scale_rfm(rfm: pd.DataFrame) -> np.ndarray:
    """Standardize R/F/M onto comparable scales -- without this, k-means
    would be dominated entirely by monetary (rupees dwarf a day-count)."""
    return StandardScaler().fit_transform(rfm[["recency", "frequency", "monetary"]])


def find_optimal_k(scaled_rfm: np.ndarray, k_range=range(2, 9), seed: int = 42) -> pd.DataFrame:
    """Inertia (elbow method) and silhouette score for each candidate k, so
    the cluster count is chosen with evidence, not guessed."""
    rows = []
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(scaled_rfm)
        score = silhouette_score(scaled_rfm, model.labels_)
        rows.append(dict(k=k, inertia=model.inertia_, silhouette=score))
    return pd.DataFrame(rows)


def fit_kmeans(rfm: pd.DataFrame, scaled_rfm: np.ndarray, k: int, seed: int = 42) -> pd.DataFrame:
    """Fits k-means and attaches the resulting cluster label back onto the RFM table."""
    model = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(scaled_rfm)
    out = rfm.copy()
    out["cluster"] = model.labels_
    return out


def profile_clusters(rfm_with_clusters: pd.DataFrame) -> pd.DataFrame:
    """Average R/F/M and guest count per cluster -- the basis for naming
    and assigning an action to each segment."""
    profile = rfm_with_clusters.groupby("cluster").agg(
        guests=("recency", "count"),
        avg_recency=("recency", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
    )
    return profile.round(1).sort_values("avg_monetary", ascending=False)
