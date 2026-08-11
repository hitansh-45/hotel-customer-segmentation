# Hotel Guest Segmentation (RFM + K-Means)

[![Tests](https://github.com/hitansh-45/hotel-customer-segmentation/actions/workflows/tests.yml/badge.svg)](https://github.com/hitansh-45/hotel-customer-segmentation/actions/workflows/tests.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Question:** Can hotel guests be grouped into a small number of genuinely actionable segments — and does each one need a different strategy?

**[Data](#data) · [Method](#method) · [Findings](#findings) · [What the charts reveal](#what-the-charts-reveal) · [Recommendation](#recommendation) · [Limitations](#limitations) · [Run it](#run-it)**

## Data

Reuses the same guest-level booking data as the [companion cohort/LTV project](https://github.com/hitansh-45/hotel-cohort-retention-ltv)
— 7,490 confirmed bookings across 5,490 guests from a synthetic 5-hotel Indian portfolio, with a `guest_id`
added to make repeat-guest analysis possible (the original booking schema had none).

## Method

1. **RFM scoring** ([`src/analysis.py`](src/analysis.py)) — every guest reduced to three numbers:
   **Recency** (days since their last stay), **Frequency** (how many times they've booked), **Monetary**
   (total revenue generated). Frequency and Monetary here are exactly the same underlying data as the
   retention and LTV work in the companion project — this project asks a different question of the same guests.
2. **Standardization** — Recency (days), Frequency (a small integer count), and Monetary (rupees, often
   in the tens of thousands) live on wildly different scales. Without scaling them onto comparable ranges
   first, k-means would be dominated entirely by whichever number happens to be biggest (Monetary), largely
   ignoring the other two.
3. **Choosing k** — inertia (elbow method) and silhouette score computed for k=2 through 8, rather than
   guessing a cluster count.
4. **K-means clustering**, fit on the standardized R/F/M values.
5. **Segment naming** — each cluster's actual average R/F/M profile is inspected and mapped to a business
   name and one recommended action, rather than referring to guests as "cluster 2."

## Findings

k=4 was chosen over the alternatives after comparing cluster profiles directly (see [`run_analysis.py`](run_analysis.py))
— it produces four segments with genuinely distinct, actionable stories, where k=5 mostly just split the
repeat-guest group into three overlapping value tiers without adding a meaningfully new segment.

| Segment | Guests | Avg Recency | Avg Frequency | Avg Monetary |
|---|---|---|---|---|
| **Champions** | 205 | 140 days | 4.3 | Rs 156,842 |
| **Growing guests** | 882 | 127 days | 2.1 | Rs 85,733 |
| **Lapsed one-timers** | 1,987 | 265 days | 1.1 | Rs 33,525 |
| **Recent one-timers** | 2,416 | 83 days | 1.1 | Rs 29,637 |

**Champions** — the smallest group by guest count but the highest-value by far — line up closely with the
Corporate/Government segments that already showed the strongest retention in the companion cohort project.
Same underlying guests surfacing as the standout segment two different, independent ways.

## What the charts reveal

![K selection](output/k_selection.png)

The elbow flattens noticeably after k=3-4, and silhouette score is highest at k=2 but stays reasonably
strong through k=5 before dropping off — evidence that k=4 is a defensible choice, not the only one, and
that k=2 would be more "statistically clean" at the cost of collapsing two genuinely different guest types
(recent vs. lapsed one-timers) into a single bucket.

![Cluster scatter](output/cluster_scatter.png)

Champions (cluster 1, red) and Growing guests (cluster 2, pink) separate clearly on this frequency-vs-monetary
view. But **Recent one-timers and Lapsed one-timers overlap almost completely here** — they have nearly
identical frequency (1.1) and monetary value (~Rs 30-34k). This isn't a flaw in the clustering; it's a real
limitation of viewing a 3-dimensional clustering result in 2 dimensions.

![Recency scatter](output/recency_scatter.png)

Swapping the x-axis to Recency makes the missing split visible: a clean division around day 175. These two
segments are genuinely different guests — one group just visited, the other hasn't been back in months —
but that difference only shows up on the axis that actually contains it.

## Recommendation

- **Champions (205 guests):** protect and reward — dedicated relationship contact, exclusive perks. Given
  the overlap with the high-retention Corporate/Government segment, this is likely where a formal corporate
  loyalty program would concentrate the most value per guest.
- **Growing guests (882 guests):** nurture toward Champion status — loyalty tier upgrade, personalized upsell.
- **Lapsed one-timers (1,987 guests):** a win-back campaign — they behave identically to Recent one-timers
  on spend and frequency, the only difference is elapsed time, which is exactly the kind of guest a
  well-timed re-engagement offer is built for.
- **Recent one-timers (2,416 guests):** the immediate post-stay window is the highest-leverage moment to
  convert a one-time guest into a repeat one — a loyalty signup prompt or second-stay incentive shortly
  after checkout, before they drift into the lapsed segment.

## Limitations

- **k=4 was chosen by comparing a small number of candidate cluster counts (k=2-8) qualitatively, not by
  a single automated rule.** Elbow and silhouette scores both plausibly support k=2 or k=5 as well — the
  choice of k=4 reflects which segmentation tells the most useful business story, which is a judgment call,
  not a purely statistical one.
- **RFM only uses three dimensions.** Room type preference, booking source, and market segment (all
  available in the underlying data) likely carry additional segmentation signal that a pure RFM model doesn't capture.
- **Segments are a snapshot of one year, not a live/updating model.** A guest recently classified as
  "Lapsed" could return the next day — this analysis would need to be re-run periodically against fresh
  data to stay useful operationally, not treated as a permanent label per guest.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_analysis.py   # prints RFM table, k selection, segment profiles + actions; regenerates charts in output/
```

## Tests

8 unit tests cover RFM calculation, scaling, k-selection, and cluster profiling against small hand-built
guest histories with arithmetic-verified expected values. CI runs the suite on every push.

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```
