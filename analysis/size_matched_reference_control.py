from pathlib import Path

import numpy as np
import pandas as pd

from fpv_revision_pipeline import DetectorBundle


BASE = Path(__file__).resolve().parent.parent
INPUT = BASE / "outputs" / "comment_1"
OUTPUT = BASE / "outputs" / "comment_2"
TARGET_N = 88089
SEEDS = [42, 43, 44]


def proportional_stratified_sample(data, target_n, seed):
    rng = np.random.default_rng(seed)
    month_counts = data["year_month"].value_counts().sort_index()
    exact = month_counts * (target_n / len(data))
    allocation = np.floor(exact).astype(int)
    remainder = target_n - int(allocation.sum())
    if remainder > 0:
        order = (exact - allocation).sort_values(ascending=False).index[:remainder]
        allocation.loc[order] += 1
    pieces = []
    for month, n_rows in allocation.items():
        group = data.loc[data["year_month"] == month]
        positions = rng.choice(len(group), size=int(n_rows), replace=False)
        pieces.append(group.iloc[np.sort(positions)])
    return pd.concat(pieces).sort_values("datetime").copy()


orlando = pd.read_csv(INPUT / "harmonized_orlando.csv.gz", parse_dates=["datetime"])
coverage = pd.read_csv(INPUT / "monthly_data_coverage.csv")
eligible = set(
    coverage.loc[
        (coverage["site"] == "Orlando") & coverage["eligible_primary_month"], "year_month"
    ].astype(str)
)
reference = orlando.loc[
    (orlando["year"] == 2022) & orlando["year_month"].isin(eligible)
].copy()
evaluation = orlando.loc[
    (orlando["year"] >= 2023) & orlando["year_month"].isin(eligible)
].copy()

rows = []
for seed in SEEDS:
    sampled = proportional_stratified_sample(reference, TARGET_N, seed)
    detector = DetectorBundle().fit(sampled)
    scores = detector.score(evaluation)
    rows.append(
        {
            "setting": "Size-matched multi-season reference",
            "sample_seed": seed,
            "training_observations": len(sampled),
            "represented_months": ",".join(sorted(sampled["year_month"].unique())),
            "if_rate_pct": 100.0 * scores["if_anomaly"].mean(),
            "ae_rate_pct": 100.0 * scores["ae_anomaly"].mean(),
            "intersection_rate_pct": 100.0 * scores["intersection_anomaly"].mean(),
            "union_count": int(scores["union_anomaly"].sum()),
            "union_rate_pct": 100.0 * scores["union_anomaly"].mean(),
        }
    )

results = pd.DataFrame(rows)
results.to_csv(OUTPUT / "size_matched_multiseason_control.csv", index=False)
summary = results[["if_rate_pct", "ae_rate_pct", "intersection_rate_pct", "union_rate_pct"]].agg(
    ["mean", "min", "max", "std"]
)
summary.to_csv(OUTPUT / "size_matched_multiseason_control_summary.csv")
print(results.round(5).to_string(index=False))
print("\nSUMMARY")
print(summary.round(5).to_string())
