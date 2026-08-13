from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fpv_revision_pipeline import DetectorBundle, FEATURES


BASE = Path(__file__).resolve().parent.parent
INPUT = BASE / "outputs" / "comment_1"
OUTPUT = BASE / "outputs" / "comment_2"
FIGURES = OUTPUT / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def detector_summary(name, detector, evaluation):
    scores = detector.score(evaluation)
    row = {
        "reference_setting": name,
        "training_observations": np.nan,
        "if_threshold": detector.if_threshold,
        "ae_threshold": detector.ae_threshold,
        "evaluation_observations": len(evaluation),
        "if_count": int(scores["if_anomaly"].sum()),
        "if_rate_pct": 100.0 * scores["if_anomaly"].mean(),
        "ae_count": int(scores["ae_anomaly"].sum()),
        "ae_rate_pct": 100.0 * scores["ae_anomaly"].mean(),
        "intersection_count": int(scores["intersection_anomaly"].sum()),
        "intersection_rate_pct": 100.0 * scores["intersection_anomaly"].mean(),
        "union_count": int(scores["union_anomaly"].sum()),
        "union_rate_pct": 100.0 * scores["union_anomaly"].mean(),
    }
    return row, scores


orlando = pd.read_csv(INPUT / "harmonized_orlando.csv.gz", parse_dates=["datetime"])
coverage = pd.read_csv(INPUT / "monthly_data_coverage.csv")
eligible_2022 = set(
    coverage.loc[
        (coverage["site"] == "Orlando")
        & coverage["eligible_primary_month"]
        & coverage["year_month"].astype(str).str.startswith("2022-"),
        "year_month",
    ].astype(str)
)
eligible_later = set(
    coverage.loc[
        (coverage["site"] == "Orlando")
        & coverage["eligible_primary_month"]
        & (coverage["year_month"].astype(str) >= "2023-01"),
        "year_month",
    ].astype(str)
)

reference = orlando.loc[
    (orlando["year"] == 2022) & orlando["year_month"].isin(eligible_2022)
].copy()
evaluation = orlando.loc[
    (orlando["year"] >= 2023) & orlando["year_month"].isin(eligible_later)
].copy()

baseline = DetectorBundle().fit(reference)
reference_scores = baseline.score(reference)
reference_scored = pd.concat(
    [reference.reset_index(drop=True), reference_scores.reset_index(drop=True)], axis=1
)

reference_quality = coverage.loc[
    (coverage["site"] == "Orlando") & coverage["year_month"].isin(sorted(eligible_2022)),
    [
        "year_month",
        "raw_rows",
        "core_valid_rows",
        "valid_operational_rows",
        "raw_timestamp_coverage_pct",
        "core_sensor_availability_pct",
        "retained_pct_of_raw",
    ],
].copy()

monthly_feature_rows = []
for month, group in reference_scored.groupby("year_month", sort=True):
    row = {
        "year_month": month,
        "operational_observations": len(group),
        "panel_sensor_count_min": int(group["valid_panel_sensor_count"].min()),
        "panel_sensor_count_median": float(group["valid_panel_sensor_count"].median()),
        "all_15_panel_sensors_available_pct": 100.0
        * float((group["valid_panel_sensor_count"] == 15).mean()),
        "poa_sensor_count_min": int(group["valid_poa_sensor_count"].min()),
        "poa_sensor_count_median": float(group["valid_poa_sensor_count"].median()),
        "all_3_poa_sensors_available_pct": 100.0
        * float((group["valid_poa_sensor_count"] == 3).mean()),
        "power_available_pct": 100.0 * float(group["power_kw"].notna().mean()),
        "preliminary_if_flag_rate_pct": 100.0 * float(group["if_anomaly"].mean()),
        "preliminary_ae_flag_rate_pct": 100.0 * float(group["ae_anomaly"].mean()),
        "preliminary_union_flag_rate_pct": 100.0 * float(group["union_anomaly"].mean()),
    }
    for feature in FEATURES + ["water_temp_c"]:
        row[f"{feature}_median"] = float(group[feature].median())
        row[f"{feature}_q25"] = float(group[feature].quantile(0.25))
        row[f"{feature}_q75"] = float(group[feature].quantile(0.75))
    monthly_feature_rows.append(row)
monthly_features = pd.DataFrame(monthly_feature_rows)
reference_quality = reference_quality.merge(monthly_features, on="year_month", how="left")
reference_quality.to_csv(OUTPUT / "orlando_2022_reference_month_audit.csv", index=False)

range_checks = {
    "poa_below_50": int((reference["poa_wm2"] < 50).sum()),
    "poa_above_1500": int((reference["poa_wm2"] > 1500).sum()),
    "panel_temp_outside_bounds": int(
        ((reference["panel_temp_c"] < -40) | (reference["panel_temp_c"] > 100)).sum()
    ),
    "water_temp_outside_bounds": int(
        ((reference["water_temp_c"] < -5) | (reference["water_temp_c"] > 50)).sum()
    ),
    "ambient_temp_outside_bounds": int(
        ((reference["ambient_temp_c"] < -40) | (reference["ambient_temp_c"] > 60)).sum()
    ),
    "rh_outside_bounds": int(((reference["rh_pct"] < 0) | (reference["rh_pct"] > 100)).sum()),
    "missing_core_feature_cells": int(reference[FEATURES].isna().sum().sum()),
    "panel_sensor_count_below_8": int((reference["valid_panel_sensor_count"] < 8).sum()),
}

reference_flag_summary = {
    "reference_observations": len(reference),
    "eligible_reference_months": sorted(eligible_2022),
    "preliminary_if_count": int(reference_scores["if_anomaly"].sum()),
    "preliminary_if_rate_pct": 100.0 * float(reference_scores["if_anomaly"].mean()),
    "preliminary_ae_count": int(reference_scores["ae_anomaly"].sum()),
    "preliminary_ae_rate_pct": 100.0 * float(reference_scores["ae_anomaly"].mean()),
    "preliminary_intersection_count": int(reference_scores["intersection_anomaly"].sum()),
    "preliminary_intersection_rate_pct": 100.0
    * float(reference_scores["intersection_anomaly"].mean()),
    "preliminary_union_count": int(reference_scores["union_anomaly"].sum()),
    "preliminary_union_rate_pct": 100.0 * float(reference_scores["union_anomaly"].mean()),
    "range_checks": range_checks,
}

baseline_row, baseline_eval_scores = detector_summary("Full eligible 2022", baseline, evaluation)
baseline_row["training_observations"] = len(reference)

screen_mask = reference_scores["union_anomaly"].to_numpy(dtype=bool)
screened_reference = reference.loc[~screen_mask].copy()
screened_detector = DetectorBundle().fit(screened_reference)
screened_row, screened_eval_scores = detector_summary(
    "Full 2022 after preliminary union screening", screened_detector, evaluation
)
screened_row["training_observations"] = len(screened_reference)

reference_windows = {
    "Early eligible 2022 (Feb-Aug)": reference.loc[reference["year_month"] <= "2022-08"].copy(),
    "Late eligible 2022 (Jul-Dec)": reference.loc[reference["year_month"] >= "2022-07"].copy(),
}

sensitivity_rows = [baseline_row, screened_row]
evaluation_scores = {
    "Full eligible 2022": baseline_eval_scores,
    "Full 2022 after preliminary union screening": screened_eval_scores,
}
for name, train in reference_windows.items():
    model = DetectorBundle().fit(train)
    row, scores = detector_summary(name, model, evaluation)
    row["training_observations"] = len(train)
    sensitivity_rows.append(row)
    evaluation_scores[name] = scores

sensitivity = pd.DataFrame(sensitivity_rows)
baseline_flags = evaluation_scores["Full eligible 2022"]["union_anomaly"].astype(bool).to_numpy()
for idx, row in sensitivity.iterrows():
    flags = evaluation_scores[row["reference_setting"]]["union_anomaly"].astype(bool).to_numpy()
    intersection = int(np.logical_and(baseline_flags, flags).sum())
    union = int(np.logical_or(baseline_flags, flags).sum())
    sensitivity.loc[idx, "union_flag_jaccard_vs_baseline"] = intersection / union if union else 1.0
    monthly_current = (
        pd.DataFrame({"year_month": evaluation["year_month"].to_numpy(), "flag": flags.astype(int)})
        .groupby("year_month")["flag"]
        .mean()
        .sort_index()
    )
    monthly_baseline = (
        pd.DataFrame(
            {"year_month": evaluation["year_month"].to_numpy(), "flag": baseline_flags.astype(int)}
        )
        .groupby("year_month")["flag"]
        .mean()
        .sort_index()
    )
    sensitivity.loc[idx, "monthly_rate_correlation_vs_baseline"] = float(
        np.corrcoef(monthly_baseline.to_numpy(), monthly_current.to_numpy())[0, 1]
    )

sensitivity.to_csv(OUTPUT / "orlando_reference_split_sensitivity.csv", index=False)

screening_effect = pd.DataFrame(
    [
        {
            "comparison": "Baseline versus screened-reference model",
            "reference_rows_removed": int(screen_mask.sum()),
            "reference_rows_removed_pct": 100.0 * float(screen_mask.mean()),
            "baseline_future_union_count": int(baseline_eval_scores["union_anomaly"].sum()),
            "screened_future_union_count": int(screened_eval_scores["union_anomaly"].sum()),
            "baseline_future_union_rate_pct": 100.0
            * float(baseline_eval_scores["union_anomaly"].mean()),
            "screened_future_union_rate_pct": 100.0
            * float(screened_eval_scores["union_anomaly"].mean()),
            "absolute_rate_change_percentage_points": 100.0
            * float(
                screened_eval_scores["union_anomaly"].mean()
                - baseline_eval_scores["union_anomaly"].mean()
            ),
            "flag_jaccard": float(
                sensitivity.loc[
                    sensitivity["reference_setting"]
                    == "Full 2022 after preliminary union screening",
                    "union_flag_jaccard_vs_baseline",
                ].iloc[0]
            ),
        }
    ]
)
screening_effect.to_csv(OUTPUT / "reference_screening_effect.csv", index=False)

summary = {
    "reference_audit": reference_flag_summary,
    "future_evaluation_observations": len(evaluation),
    "alternative_reference_windows": {
        name: {"observations": len(data), "months": sorted(data["year_month"].unique().tolist())}
        for name, data in reference_windows.items()
    },
    "interpretation": [
        "The reference period is an unsupervised operational baseline, not verified fault-free data.",
        "Preliminary score screening is a sensitivity test and not independent fault confirmation.",
        "Alternative chronological windows evaluate dependence on the selected reference period.",
    ],
}
(OUTPUT / "reference_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
x = pd.to_datetime(reference_quality["year_month"] + "-01")
axes[0].plot(x, reference_quality["raw_timestamp_coverage_pct"], marker="o", label="Timestamp coverage")
axes[0].plot(x, reference_quality["core_sensor_availability_pct"], marker="o", label="Core-sensor availability")
axes[0].axhline(90, color="gray", linestyle="--", linewidth=1, label="90% coverage criterion")
axes[0].set_ylabel("Availability (%)")
axes[0].set_ylim(85, 101)
axes[0].legend(ncol=3, fontsize=8)
axes[0].set_title("Orlando 2022 reference-period audit")
axes[1].plot(x, reference_quality["poa_wm2_median"], marker="o", label="POA irradiance")
axes[1].set_ylabel("Median POA (W m$^{-2}$)")
axes[1].legend(fontsize=8)
axes[2].plot(x, reference_quality["panel_temp_c_median"], marker="o", label="Panel temperature")
axes[2].plot(x, reference_quality["water_temp_c_median"], marker="o", label="Water temperature")
axes[2].plot(x, reference_quality["ambient_temp_c_median"], marker="o", label="Ambient temperature")
axes[2].set_ylabel("Monthly median (°C)")
axes[2].set_xlabel("Eligible reference month")
axes[2].legend(ncol=3, fontsize=8)
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(FIGURES / "orlando_2022_reference_audit.png", dpi=180, bbox_inches="tight")
plt.close(fig)

fig, axis = plt.subplots(figsize=(10, 5))
labels = sensitivity["reference_setting"].replace(
    {
        "Full eligible 2022": "Full 2022",
        "Full 2022 after preliminary union screening": "Screened 2022",
        "Early eligible 2022 (Feb-Aug)": "Early 2022",
        "Late eligible 2022 (Jul-Dec)": "Late 2022",
    }
)
bars = axis.bar(labels, sensitivity["union_rate_pct"], color=["#2A6F89", "#4C956C", "#F4A261", "#8E6C8A"])
axis.axhline(baseline_row["union_rate_pct"], color="black", linestyle="--", linewidth=1)
axis.set_ylabel("Future Orlando union flagging rate (%)")
axis.set_title("Sensitivity to reference-period screening and chronological window")
axis.tick_params(axis="x", rotation=15)
for bar, value in zip(bars, sensitivity["union_rate_pct"]):
    axis.text(bar.get_x() + bar.get_width() / 2, value + 0.08, f"{value:.2f}%", ha="center", va="bottom")
fig.tight_layout()
fig.savefig(FIGURES / "orlando_reference_split_sensitivity.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print("REFERENCE FLAG SUMMARY")
print(json.dumps(reference_flag_summary, indent=2))
print("\nSENSITIVITY")
print(sensitivity.round(5).to_string(index=False))
print(f"\nOutputs written to {OUTPUT}")
