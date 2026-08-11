"""Runs RFM scoring + k-means segmentation and saves charts to output/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
import analysis as A  # noqa: E402
import visualize as V  # noqa: E402

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

K = 4  # chosen after comparing k=4 vs k=5: k=4 gives the cleanest, most distinct segment story

# Segment names + one action each, assigned to whichever cluster matches the
# profile once fitted (see the printed profile table to confirm the mapping).
SEGMENT_PLAYBOOK = {
    "Recent one-timers":  "Convert to repeat guests -- post-stay email sequence, loyalty program signup offer.",
    "Lapsed one-timers":  "Win-back campaign -- targeted discount or personalized outreach; they haven't returned.",
    "Growing guests":     "Nurture toward VIP status -- loyalty tier upgrade, personalized upsell on next booking.",
    "Champions":          "Protect and reward -- dedicated account contact, exclusive perks, direct relationship (this segment mirrors the high-retention Corporate/Government guests from the cohort analysis).",
}


def name_segments(profile):
    """Maps cluster numbers to business names based on their actual RFM profile,
    rather than hardcoding cluster IDs (which can shift between runs/seeds)."""
    named = {}
    for cluster_id, row in profile.iterrows():
        if row["avg_frequency"] >= 3:
            named[cluster_id] = "Champions"
        elif row["avg_frequency"] >= 1.5:
            named[cluster_id] = "Growing guests"
        elif row["avg_recency"] < 150:
            named[cluster_id] = "Recent one-timers"
        else:
            named[cluster_id] = "Lapsed one-timers"
    return named


def main():
    confirmed = A.load_data(DATA_DIR)
    rfm = A.build_rfm_table(confirmed)
    scaled = A.scale_rfm(rfm)

    k_search = A.find_optimal_k(scaled)
    print("--- k selection (elbow + silhouette) ---")
    print(k_search)

    clustered = A.fit_kmeans(rfm, scaled, k=K)
    profile = A.profile_clusters(clustered)
    names = name_segments(profile)

    print(f"\n--- Segment profile (k={K}) ---")
    profile_named = profile.copy()
    profile_named["segment"] = profile_named.index.map(names)
    print(profile_named)

    print("\n--- Recommended action per segment ---")
    for cluster_id, name in names.items():
        print(f"{name} ({profile.loc[cluster_id, 'guests']:.0f} guests): {SEGMENT_PLAYBOOK[name]}")

    V.save_k_selection_chart(k_search, OUTPUT_DIR / "k_selection.png")
    V.save_cluster_scatter(clustered, OUTPUT_DIR / "cluster_scatter.png")
    V.save_recency_scatter(clustered, OUTPUT_DIR / "recency_scatter.png")
    print(f"\nCharts saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
