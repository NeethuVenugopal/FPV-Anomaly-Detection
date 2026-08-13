"""Reviewer 1 Comment 6: branch ablation, calibration, clustering and prompt routing.

This analysis deliberately does not estimate accuracy or false-positive rate because
verified normal/fault labels are unavailable.  A physics-nominal proxy is reported
separately and must not be interpreted as ground truth.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from fpv_revision_pipeline import DetectorBundle, FEATURES, SEED, set_reproducibility


BASE = Path(__file__).resolve().parent.parent
COMMENT1 = BASE / "outputs" / "comment_1"
OUTPUT = BASE / "outputs" / "detector_branch_threshold"
QUANTILES = (0.975, 0.99, 0.995)
CLUSTER_SEEDS = (42, 43, 44, 45, 46)
RULE_COLUMNS = {
    "Isolation Forest": "if_anomaly",
    "Dense autoencoder": "ae_anomaly",
    "Intersection": "intersection_anomaly",
    "Union": "union_anomaly",
}


def require_inputs() -> None:
    required = [
        COMMENT1 / "harmonized_orlando.csv.gz",
        COMMENT1 / "monthly_data_coverage.csv",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Run python fpv_revision_pipeline.py first. Missing: " + ", ".join(missing)
        )


def load_orlando_periods() -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(COMMENT1 / "harmonized_orlando.csv.gz", parse_dates=["datetime"])
    coverage = pd.read_csv(COMMENT1 / "monthly_data_coverage.csv")
    eligibility = coverage["eligible_primary_month"]
    if eligibility.dtype != bool:
        eligibility = eligibility.astype(str).str.lower().eq("true")
    eligible = set(
        coverage.loc[(coverage["site"] == "Orlando") & eligibility, "year_month"].astype(str)
    )
    reference = data.loc[
        (data["year"] == 2022) & data["year_month"].astype(str).isin(eligible)
    ].copy()
    evaluation = data.loc[
        (data["year"] >= 2023) & data["year_month"].astype(str).isin(eligible)
    ].copy()
    return reference.reset_index(drop=True), evaluation.reset_index(drop=True)


def flags_from_scores(
    scores: pd.DataFrame, if_threshold: float, ae_threshold: float
) -> pd.DataFrame:
    if_flag = scores["if_score"].to_numpy() > if_threshold
    ae_flag = scores["ae_score"].to_numpy() > ae_threshold
    return pd.DataFrame(
        {
            "if_anomaly": if_flag.astype(int),
            "ae_anomaly": ae_flag.astype(int),
            "intersection_anomaly": (if_flag & ae_flag).astype(int),
            "union_anomaly": (if_flag | ae_flag).astype(int),
        }
    )


def summarize_flags(flags: pd.DataFrame, label: str) -> pd.DataFrame:
    n = len(flags)
    rows = []
    for rule, column in RULE_COLUMNS.items():
        count = int(flags[column].sum())
        rows.append(
            {
                "setting": label,
                "rule": rule,
                "observations": n,
                "flag_count": count,
                "flag_rate_pct": 100.0 * count / n,
            }
        )
    return pd.DataFrame(rows)


def threshold_sensitivity(
    reference_scores: pd.DataFrame, evaluation_scores: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    paired_rows = []
    grid_rows = []
    for quantile in QUANTILES:
        if_threshold = float(reference_scores["if_score"].quantile(quantile))
        ae_threshold = float(reference_scores["ae_score"].quantile(quantile))
        flags = flags_from_scores(evaluation_scores, if_threshold, ae_threshold)
        row = {
            "reference_quantile": quantile,
            "if_threshold": if_threshold,
            "ae_threshold": ae_threshold,
        }
        for rule, column in RULE_COLUMNS.items():
            key = rule.lower().replace(" ", "_")
            count = int(flags[column].sum())
            row[f"{key}_count"] = count
            row[f"{key}_rate_pct"] = 100.0 * count / len(flags)
        paired_rows.append(row)

    for if_quantile, ae_quantile in itertools.product(QUANTILES, repeat=2):
        if_threshold = float(reference_scores["if_score"].quantile(if_quantile))
        ae_threshold = float(reference_scores["ae_score"].quantile(ae_quantile))
        flags = flags_from_scores(evaluation_scores, if_threshold, ae_threshold)
        grid_rows.append(
            {
                "if_reference_quantile": if_quantile,
                "ae_reference_quantile": ae_quantile,
                "if_threshold": if_threshold,
                "ae_threshold": ae_threshold,
                "union_count": int(flags["union_anomaly"].sum()),
                "union_rate_pct": 100.0 * flags["union_anomaly"].mean(),
                "intersection_count": int(flags["intersection_anomaly"].sum()),
                "intersection_rate_pct": 100.0 * flags["intersection_anomaly"].mean(),
            }
        )
    return pd.DataFrame(paired_rows), pd.DataFrame(grid_rows)


def physics_nominal_proxy(frame: pd.DataFrame) -> pd.Series:
    """Conservative cooling-state proxy, not a verified normal/fault label."""
    return (
        frame["poa_wm2"].ge(200.0)
        & frame["delta_panel_water_c"].abs().le(5.0)
        & frame["panel_temp_c"].ge(frame["ambient_temp_c"])
    )


def nominal_proxy_summary(evaluation: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    proxy = physics_nominal_proxy(evaluation).to_numpy()
    rows = []
    for rule, column in RULE_COLUMNS.items():
        selected = flags[column].to_numpy(dtype=bool)
        flag_count = int(selected.sum())
        proxy_count = int((selected & proxy).sum())
        rows.append(
            {
                "rule": rule,
                "flag_count": flag_count,
                "physics_nominal_proxy_count": proxy_count,
                "physics_nominal_proxy_pct_of_flags": (
                    100.0 * proxy_count / flag_count if flag_count else np.nan
                ),
                "interpretation_limit": "Proxy only; not a false-positive rate",
            }
        )
    return pd.DataFrame(rows)


def choose_cluster_count(values: np.ndarray) -> tuple[int, pd.DataFrame]:
    n = len(values)
    max_k = min(6, max(2, n // 20), n - 1)
    rows = []
    for k in range(2, max_k + 1):
        labels = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit_predict(values)
        score = float(silhouette_score(values, labels))
        rows.append({"k": k, "silhouette_score": score})
    table = pd.DataFrame(rows)
    chosen = int(table.loc[table["silhouette_score"].idxmax(), "k"])
    return chosen, table


def centroid_guardrail_label(row: pd.Series) -> tuple[str, str]:
    if row["delta_panel_water_c"] > 15.0 and 20.0 <= row["rh_pct"] <= 90.0:
        return "Thermal-trapping candidate", "LLM diagnostic prompt"
    if row["poa_wm2"] >= 200.0 and row["ambient_temp_c"] > row["panel_temp_c"]:
        return "Sensor-inversion candidate", "Sensor-quality alert; withhold causal LLM prompt"
    if (
        row["poa_wm2"] >= 200.0
        and abs(row["delta_panel_water_c"]) <= 5.0
        and row["panel_temp_c"] >= row["ambient_temp_c"]
    ):
        return "Physics-nominal cooling proxy", "Nominal context; no maintenance prompt"
    return "Unresolved statistical deviation", "Expert-review prompt"


def cluster_rule(
    evaluation: pd.DataFrame,
    scaled_values: np.ndarray,
    flags: pd.DataFrame,
    rule: str,
    column: str,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    mask = flags[column].to_numpy(dtype=bool)
    selected_values = scaled_values[mask]
    selected = evaluation.loc[mask].reset_index(drop=True)
    if len(selected) < 40:
        return (
            {
                "rule": rule,
                "flag_count": len(selected),
                "chosen_k": np.nan,
                "silhouette_score": np.nan,
                "mean_pairwise_ari": np.nan,
                "minimum_pairwise_ari": np.nan,
                "stability_note": "Too few flags for stable clustering assessment",
            },
            pd.DataFrame(),
            pd.DataFrame(),
        )

    chosen_k, k_scores = choose_cluster_count(selected_values)
    label_sets = []
    fitted_models = []
    for seed in CLUSTER_SEEDS:
        model = KMeans(n_clusters=chosen_k, random_state=seed, n_init=20).fit(selected_values)
        fitted_models.append(model)
        label_sets.append(model.labels_)
    pairwise_ari = [
        adjusted_rand_score(label_sets[i], label_sets[j])
        for i in range(len(label_sets))
        for j in range(i + 1, len(label_sets))
    ]
    base_labels = label_sets[0]
    selected = selected.assign(cluster=base_labels)
    centroids = selected.groupby("cluster", as_index=False)[FEATURES].median()
    counts = selected.groupby("cluster").size().rename("cluster_observations").reset_index()
    centroids = centroids.merge(counts, on="cluster", how="left")
    labels_actions = centroids.apply(centroid_guardrail_label, axis=1)
    centroids["guardrail_category"] = [item[0] for item in labels_actions]
    centroids["prompt_routing"] = [item[1] for item in labels_actions]
    centroids.insert(0, "rule", rule)
    k_scores.insert(0, "rule", rule)
    chosen_silhouette = float(
        k_scores.loc[k_scores["k"] == chosen_k, "silhouette_score"].iloc[0]
    )
    summary = {
        "rule": rule,
        "flag_count": len(selected),
        "chosen_k": chosen_k,
        "silhouette_score": chosen_silhouette,
        "mean_pairwise_ari": float(np.mean(pairwise_ari)),
        "minimum_pairwise_ari": float(np.min(pairwise_ari)),
        "stability_note": "Same flagged observations; five K-means initializations",
    }
    return summary, centroids, k_scores


def main() -> None:
    set_reproducibility()
    require_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reference, evaluation = load_orlando_periods()

    detector = DetectorBundle().fit(reference)
    reference_scores = detector.score(reference)
    evaluation_scores = detector.score(evaluation)
    baseline_flags = evaluation_scores[list(RULE_COLUMNS.values())].reset_index(drop=True)

    ablation = summarize_flags(baseline_flags, "Orlando temporal, 99th-percentile thresholds")
    ablation.to_csv(OUTPUT / "branch_ablation_counts.csv", index=False)

    paired, grid = threshold_sensitivity(reference_scores, evaluation_scores)
    paired.to_csv(OUTPUT / "paired_threshold_sensitivity.csv", index=False)
    grid.to_csv(OUTPUT / "union_threshold_grid.csv", index=False)

    proxy = nominal_proxy_summary(evaluation, baseline_flags)
    proxy.to_csv(OUTPUT / "physics_nominal_proxy_by_rule.csv", index=False)

    scaled_evaluation = detector.scaler.transform(evaluation[FEATURES].to_numpy(dtype=np.float64))
    stability_rows = []
    centroid_tables = []
    k_score_tables = []
    for rule, column in RULE_COLUMNS.items():
        summary, centroids, k_scores = cluster_rule(
            evaluation, scaled_evaluation, baseline_flags, rule, column
        )
        stability_rows.append(summary)
        if not centroids.empty:
            centroid_tables.append(centroids)
        if not k_scores.empty:
            k_score_tables.append(k_scores)
    stability = pd.DataFrame(stability_rows)
    centroids = pd.concat(centroid_tables, ignore_index=True) if centroid_tables else pd.DataFrame()
    k_scores = pd.concat(k_score_tables, ignore_index=True) if k_score_tables else pd.DataFrame()
    stability.to_csv(OUTPUT / "cluster_stability_by_rule.csv", index=False)
    centroids.to_csv(OUTPUT / "cluster_centroids_and_prompt_routing.csv", index=False)
    k_scores.to_csv(OUTPUT / "cluster_k_silhouette_scores.csv", index=False)

    prompt_effect = (
        centroids.groupby(["rule", "prompt_routing"], as_index=False)
        .agg(clusters=("cluster", "size"), observations=("cluster_observations", "sum"))
        if not centroids.empty
        else pd.DataFrame()
    )
    prompt_effect.to_csv(OUTPUT / "downstream_prompt_effect.csv", index=False)

    overlap = {
        "if_ae_intersection_count": int(baseline_flags["intersection_anomaly"].sum()),
        "if_ae_union_count": int(baseline_flags["union_anomaly"].sum()),
        "if_ae_jaccard": float(
            baseline_flags["intersection_anomaly"].sum()
            / baseline_flags["union_anomaly"].sum()
        ),
    }
    run_summary = {
        "reference_observations": len(reference),
        "evaluation_observations": len(evaluation),
        "features_used_for_detection_and_clustering": FEATURES,
        "power_used_for_detection_or_clustering": False,
        "reference_threshold_quantile": 0.99,
        "if_threshold": detector.if_threshold,
        "ae_threshold": detector.ae_threshold,
        "branch_overlap": overlap,
        "physics_nominal_proxy_warning": (
            "This proxy is not ground truth and cannot be reported as a false-positive rate."
        ),
    }
    (OUTPUT / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    print("BRANCH ABLATION")
    print(ablation.round(5).to_string(index=False))
    print("\nPAIRED THRESHOLD SENSITIVITY")
    print(paired.round(5).to_string(index=False))
    print("\nPHYSICS-NOMINAL PROXY (NOT A FALSE-POSITIVE RATE)")
    print(proxy.round(5).to_string(index=False))
    print("\nCLUSTER STABILITY")
    print(stability.round(5).to_string(index=False))
    print("\nDOWNSTREAM PROMPT EFFECT")
    print(prompt_effect.to_string(index=False) if not prompt_effect.empty else "No cluster results")
    print(f"\nOutputs written to: {OUTPUT}")


if __name__ == "__main__":
    main()
