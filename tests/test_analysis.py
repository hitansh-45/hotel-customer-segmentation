"""
Unit tests for src/analysis.py. Each test builds a small, hand-checkable
DataFrame rather than loading the full dataset, so expected values are
verified by arithmetic in the test itself.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import analysis as A  # noqa: E402


def _sample_bookings():
    # G1: two stays, most recent on 2025-08-20 -> should have low recency
    # G2: one stay, on 2025-01-10 -> should have high recency (long ago)
    return pd.DataFrame({
        "guest_id":     ["G1", "G1", "G2"],
        "checkin_date": pd.to_datetime(["2025-01-05", "2025-08-20", "2025-01-10"]),
        "total_revenue": [10000.0, 8000.0, 5000.0],
    })


# ---------------------------------------------------------------
# RFM table
# ---------------------------------------------------------------

def test_build_rfm_table_computes_recency_from_most_recent_stay():
    reference_date = pd.Timestamp("2026-01-01")
    rfm = A.build_rfm_table(_sample_bookings(), reference_date=reference_date)
    # G1's most recent stay was 2025-08-20 -> reference_date - that = 134 days
    assert rfm.loc["G1", "recency"] == 134
    # G2's only stay was 2025-01-10 -> 356 days before reference_date
    assert rfm.loc["G2", "recency"] == 356


def test_build_rfm_table_computes_frequency_as_booking_count():
    rfm = A.build_rfm_table(_sample_bookings(), reference_date=pd.Timestamp("2026-01-01"))
    assert rfm.loc["G1", "frequency"] == 2
    assert rfm.loc["G2", "frequency"] == 1


def test_build_rfm_table_computes_monetary_as_total_revenue():
    rfm = A.build_rfm_table(_sample_bookings(), reference_date=pd.Timestamp("2026-01-01"))
    assert rfm.loc["G1", "monetary"] == pytest.approx(18000.0)   # 10000 + 8000
    assert rfm.loc["G2", "monetary"] == pytest.approx(5000.0)


def test_build_rfm_table_default_reference_date_is_day_after_latest_stay():
    rfm = A.build_rfm_table(_sample_bookings())   # no reference_date passed
    # latest stay in the sample data is 2025-08-20 -> default reference = 2025-08-21
    # G1's own most recent stay IS that latest date -> recency should be exactly 1
    assert rfm.loc["G1", "recency"] == 1


# ---------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------

def test_scale_rfm_produces_standardized_columns():
    rfm = A.build_rfm_table(_sample_bookings(), reference_date=pd.Timestamp("2026-01-01"))
    scaled = A.scale_rfm(rfm)
    assert scaled.shape == (2, 3)   # 2 guests, 3 features (R, F, M)
    # standardized data should be centered near zero across the sample
    assert scaled.mean(axis=0) == pytest.approx([0, 0, 0], abs=1e-9)


# ---------------------------------------------------------------
# k selection
# ---------------------------------------------------------------

def test_find_optimal_k_returns_one_row_per_k():
    rng = np.random.default_rng(0)
    fake_rfm = pd.DataFrame({
        "recency": rng.integers(1, 365, 50),
        "frequency": rng.integers(1, 10, 50),
        "monetary": rng.integers(1000, 50000, 50),
    })
    scaled = A.scale_rfm(fake_rfm)
    result = A.find_optimal_k(scaled, k_range=range(2, 5))
    assert list(result["k"]) == [2, 3, 4]
    assert (result["inertia"] > 0).all()
    assert result["silhouette"].between(-1, 1).all()


# ---------------------------------------------------------------
# Fitting + profiling
# ---------------------------------------------------------------

def test_fit_kmeans_assigns_a_cluster_to_every_guest():
    rng = np.random.default_rng(0)
    fake_rfm = pd.DataFrame({
        "recency": rng.integers(1, 365, 50),
        "frequency": rng.integers(1, 10, 50),
        "monetary": rng.integers(1000, 50000, 50),
    })
    scaled = A.scale_rfm(fake_rfm)
    clustered = A.fit_kmeans(fake_rfm, scaled, k=3)
    assert "cluster" in clustered.columns
    assert clustered["cluster"].nunique() == 3
    assert len(clustered) == len(fake_rfm)


def test_profile_clusters_computes_correct_group_averages():
    rfm_with_clusters = pd.DataFrame({
        "recency": [10, 20, 200, 210],
        "frequency": [5, 5, 1, 1],
        "monetary": [100000, 120000, 10000, 12000],
        "cluster": [0, 0, 1, 1],
    })
    profile = A.profile_clusters(rfm_with_clusters)
    # cluster 0: high value -> should rank first (sorted by avg_monetary descending)
    assert profile.index[0] == 0
    assert profile.loc[0, "avg_monetary"] == pytest.approx(110000.0)
    assert profile.loc[0, "guests"] == 2
    assert profile.loc[1, "avg_recency"] == pytest.approx(205.0)
