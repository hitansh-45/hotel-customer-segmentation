"""Chart generation -- saves PNGs to output/ instead of popping up windows."""
import matplotlib.pyplot as plt


def save_k_selection_chart(k_search, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(k_search["k"], k_search["inertia"], marker="o")
    ax1.set_xlabel("k (number of clusters)")
    ax1.set_ylabel("Inertia")
    ax1.set_title("Elbow method")

    ax2.plot(k_search["k"], k_search["silhouette"], marker="o", color="darkorange")
    ax2.set_xlabel("k (number of clusters)")
    ax2.set_ylabel("Silhouette score")
    ax2.set_title("Silhouette score by k")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_cluster_scatter(rfm_with_clusters, path):
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(
        rfm_with_clusters["frequency"], rfm_with_clusters["monetary"],
        c=rfm_with_clusters["cluster"], cmap="tab10", alpha=0.6, s=25,
    )
    ax.set_xlabel("Frequency (number of stays)")
    ax.set_ylabel("Monetary (total revenue, Rs)")
    ax.set_title("Guest segments: frequency vs monetary value")
    legend = ax.legend(*scatter.legend_elements(), title="Cluster")
    ax.add_artist(legend)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_recency_scatter(rfm_with_clusters, path):
    """Recency vs monetary -- shows the split that the frequency/monetary
    view above cannot: two segments can share nearly identical frequency
    and monetary values and still be genuinely different guests if one
    group stopped booking long ago and the other just stayed recently."""
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(
        rfm_with_clusters["recency"], rfm_with_clusters["monetary"],
        c=rfm_with_clusters["cluster"], cmap="tab10", alpha=0.6, s=25,
    )
    ax.set_xlabel("Recency (days since last stay)")
    ax.set_ylabel("Monetary (total revenue, Rs)")
    ax.set_title("Guest segments: recency vs monetary value")
    legend = ax.legend(*scatter.legend_elements(), title="Cluster")
    ax.add_artist(legend)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
