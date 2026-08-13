"""Reviewer 1 Comment 8: end-to-end interpretability audit.

This analysis complements the Isolation-Forest-only SHAP analysis with:
1) exact per-feature autoencoder reconstruction-error contributions;
2) exact Boolean-union branch provenance;
3) standardized K-means centroid profiles; and
4) an auditable mapping from cluster-level guardrails to routing outcomes.

The outputs explain statistical flags and routing decisions. They do not establish
classification accuracy, physical fault prevalence, or causal diagnoses because
verified fault labels are unavailable.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from guardrail_sensitivity import BASELINE, classify_centroid
from detector_branch_threshold_analysis import load_orlando_periods, require_inputs
from fpv_revision_pipeline import DetectorBundle, FEATURES, SEED, set_reproducibility


BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "outputs" / "interpretability"
N_CLUSTERS = 3
SHAP_BACKGROUND_SIZE = 100
SHAP_FLAGGED_SAMPLE_SIZE = 250
SHAP_NONFLAGGED_SAMPLE_SIZE = 250


def require_shap():
    try:
        import shap
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "SHAP is required for the finalized Isolation Forest explanation. "
            "Install it in the active environment with: uv pip install shap"
        ) from exc
    return shap


def branch_provenance(scores: pd.DataFrame) -> pd.Series:
    if_flag = scores["if_anomaly"].astype(bool)
    ae_flag = scores["ae_anomaly"].astype(bool)
    return pd.Series(
        np.select(
            [if_flag & ~ae_flag, ~if_flag & ae_flag, if_flag & ae_flag],
            ["Isolation Forest only", "Autoencoder only", "Both branches"],
            default="Not union-flagged",
        ),
        index=scores.index,
        name="branch_provenance",
    )


def provenance_summary(scores: pd.DataFrame) -> pd.DataFrame:
    provenance = branch_provenance(scores)
    union_n = int(scores["union_anomaly"].sum())
    order = ["Isolation Forest only", "Autoencoder only", "Both branches"]
    counts = provenance[provenance != "Not union-flagged"].value_counts()
    return pd.DataFrame(
        {
            "branch_provenance": order,
            "flag_count": [int(counts.get(label, 0)) for label in order],
            "pct_of_union": [
                100.0 * int(counts.get(label, 0)) / union_n for label in order
            ],
            "decision_logic": [
                "IF score > IF threshold; AE score <= AE threshold",
                "AE score > AE threshold; IF score <= IF threshold",
                "IF score > IF threshold and AE score > AE threshold",
            ],
        }
    )


def fixed_sample_indices(
    candidate_indices: np.ndarray,
    requested_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a sorted, reproducible sample without replacement."""
    candidate_indices = np.asarray(candidate_indices, dtype=int)
    if len(candidate_indices) <= requested_size:
        return np.sort(candidate_indices)
    return np.sort(rng.choice(candidate_indices, size=requested_size, replace=False))


def isolation_forest_shap_audit(
    detector: DetectorBundle,
    reference: pd.DataFrame,
    evaluation: pd.DataFrame,
    scores: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, object]:
    """Explain the exact negative score_samples output with permutation SHAP.

    Fixed reference and evaluation samples make the analysis reproducible. The
    explained scalar is the same Isolation Forest anomaly score used for
    thresholding: ``-isolation_forest.score_samples(scaled_features)``.
    """
    shap = require_shap()
    rng = np.random.default_rng(SEED)

    reference_scaled = detector.scaler.transform(
        reference[FEATURES].to_numpy(dtype=np.float64)
    )
    evaluation_scaled = detector.scaler.transform(
        evaluation[FEATURES].to_numpy(dtype=np.float64)
    )

    background_indices = fixed_sample_indices(
        np.arange(len(reference_scaled)), SHAP_BACKGROUND_SIZE, rng
    )
    if_flag = scores["if_anomaly"].to_numpy(dtype=bool)
    flagged_indices = fixed_sample_indices(
        np.flatnonzero(if_flag), SHAP_FLAGGED_SAMPLE_SIZE, rng
    )
    nonflagged_indices = fixed_sample_indices(
        np.flatnonzero(~if_flag), SHAP_NONFLAGGED_SAMPLE_SIZE, rng
    )
    explained_indices = np.concatenate([flagged_indices, nonflagged_indices])
    cohorts = np.concatenate(
        [
            np.repeat("IF flagged", len(flagged_indices)),
            np.repeat("IF not flagged", len(nonflagged_indices)),
        ]
    )

    background = reference_scaled[background_indices]
    explained_values = evaluation_scaled[explained_indices]

    def anomaly_score(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        return -detector.isolation_forest.score_samples(values)

    explainer = shap.Explainer(
        anomaly_score,
        background,
        algorithm="permutation",
        feature_names=FEATURES,
        seed=SEED,
    )
    explanation = explainer(
        explained_values,
        max_evals=2 * len(FEATURES) + 1,
        batch_size=64,
        silent=True,
    )

    shap_values = np.asarray(explanation.values, dtype=np.float64)
    base_values = np.asarray(explanation.base_values, dtype=np.float64).reshape(-1)
    if base_values.size == 1:
        base_values = np.repeat(base_values, len(explained_values))
    model_scores = anomaly_score(explained_values)
    reconstructed_scores = base_values + shap_values.sum(axis=1)
    additivity_error = np.abs(model_scores - reconstructed_scores)

    importance_rows = []
    for cohort in ["All explained", "IF flagged", "IF not flagged"]:
        mask = np.ones(len(cohorts), dtype=bool) if cohort == "All explained" else cohorts == cohort
        mean_abs = np.abs(shap_values[mask]).mean(axis=0)
        mean_signed = shap_values[mask].mean(axis=0)
        ranking = pd.Series(mean_abs, index=FEATURES).rank(
            method="first", ascending=False
        )
        for feature_idx, feature in enumerate(FEATURES):
            importance_rows.append(
                {
                    "cohort": cohort,
                    "observations": int(mask.sum()),
                    "feature": feature,
                    "mean_absolute_shap": float(mean_abs[feature_idx]),
                    "mean_signed_shap": float(mean_signed[feature_idx]),
                    "importance_rank": int(ranking.loc[feature]),
                    "explained_output": "negative Isolation Forest score_samples",
                }
            )
    importance = pd.DataFrame(importance_rows)

    selected_columns = [
        column
        for column in ["datetime", "year_month", "season", *FEATURES]
        if column in evaluation.columns
    ]
    local = evaluation.iloc[explained_indices][selected_columns].reset_index(drop=True)
    local.insert(0, "evaluation_row_index", explained_indices)
    local.insert(1, "shap_cohort", cohorts)
    local["if_score"] = model_scores
    local["if_threshold"] = float(detector.if_threshold)
    local["if_anomaly"] = (model_scores > float(detector.if_threshold)).astype(int)
    local["shap_base_value"] = base_values
    local["shap_reconstructed_if_score"] = reconstructed_scores
    local["absolute_additivity_error"] = additivity_error
    for feature_idx, feature in enumerate(FEATURES):
        local[f"shap_{feature}"] = shap_values[:, feature_idx]

    metadata = {
        "shap_version": str(shap.__version__),
        "explainer": "model-agnostic permutation SHAP",
        "explained_output": "-IsolationForest.score_samples on standardized features",
        "random_seed": SEED,
        "background_source": "fixed sample from the eligible 2022 Orlando reference",
        "background_observations": len(background_indices),
        "explained_flagged_observations": len(flagged_indices),
        "explained_nonflagged_observations": len(nonflagged_indices),
        "maximum_absolute_additivity_error": float(additivity_error.max()),
        "mean_absolute_additivity_error": float(additivity_error.mean()),
        "interpretation": (
            "Positive SHAP values increase the Isolation Forest anomaly score; "
            "negative values decrease it. Results explain this branch only."
        ),
    }
    return importance, local, metadata, explanation


def reconstruction_components(
    detector: DetectorBundle, evaluation: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if detector.autoencoder is None:
        raise RuntimeError("The fitted detector has no autoencoder.")
    scaled = detector.scaler.transform(
        evaluation[FEATURES].to_numpy(dtype=np.float64)
    )
    reconstructed = detector.autoencoder.predict(scaled)
    squared_error = (scaled - reconstructed) ** 2
    row_total = squared_error.sum(axis=1)
    shares = np.divide(
        squared_error,
        row_total[:, None],
        out=np.zeros_like(squared_error),
        where=row_total[:, None] > 0,
    )
    return scaled, squared_error, shares


def aggregate_ae_contributions(
    squared_error: np.ndarray,
    shares: np.ndarray,
    group_labels: np.ndarray,
    group_name: str,
) -> pd.DataFrame:
    rows = []
    for label in pd.unique(group_labels):
        mask = group_labels == label
        if not mask.any():
            continue
        group_error = squared_error[mask]
        group_shares = shares[mask]
        aggregate_total = float(group_error.sum())
        dominant = np.argmax(group_error, axis=1)
        for feature_idx, feature in enumerate(FEATURES):
            rows.append(
                {
                    group_name: label,
                    "observations": int(mask.sum()),
                    "feature": feature,
                    "mean_squared_reconstruction_component": float(
                        group_error[:, feature_idx].mean()
                    ),
                    "median_row_contribution_pct": float(
                        100.0 * np.median(group_shares[:, feature_idx])
                    ),
                    "aggregate_error_contribution_pct": (
                        100.0 * float(group_error[:, feature_idx].sum()) / aggregate_total
                        if aggregate_total > 0
                        else np.nan
                    ),
                    "dominant_feature_count": int((dominant == feature_idx).sum()),
                    "dominant_feature_pct": float(
                        100.0 * (dominant == feature_idx).mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def fit_union_clusters(
    evaluation: pd.DataFrame,
    scaled: np.ndarray,
    scores: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    union_mask = scores["union_anomaly"].to_numpy(dtype=bool)
    union_scaled = scaled[union_mask]
    union_frame = evaluation.loc[union_mask, FEATURES].reset_index(drop=True)

    model = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=SEED,
        n_init=20,
    ).fit(union_scaled)
    labels = model.labels_

    union_frame["cluster"] = labels
    original_medians = union_frame.groupby("cluster", as_index=False)[FEATURES].median()
    counts = (
        union_frame.groupby("cluster")
        .size()
        .rename("cluster_observations")
        .reset_index()
    )
    original_medians = original_medians.merge(counts, on="cluster", how="left")

    standardized = pd.DataFrame(model.cluster_centers_, columns=FEATURES)
    standardized.insert(0, "cluster", np.arange(N_CLUSTERS))
    standardized_long = standardized.melt(
        id_vars="cluster",
        value_vars=FEATURES,
        var_name="feature",
        value_name="standardized_cluster_center",
    )
    standardized_long["absolute_standardized_center"] = standardized_long[
        "standardized_cluster_center"
    ].abs()
    standardized_long["within_cluster_importance_rank"] = standardized_long.groupby(
        "cluster"
    )["absolute_standardized_center"].rank(method="first", ascending=False).astype(int)

    return labels, original_medians, standardized_long


def routing_audit(original_medians: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in original_medians.iterrows():
        category, routing = classify_centroid(
            row,
            thermal_delta_c=float(BASELINE["thermal_delta_c"]),
            nominal_poa_wm2=float(BASELINE["nominal_poa_wm2"]),
            nominal_abs_delta_c=float(BASELINE["nominal_abs_delta_c"]),
        )
        thermal_triggered = bool(
            row["delta_panel_water_c"] > BASELINE["thermal_delta_c"]
        )
        if thermal_triggered:
            predicate = (
                f"median delta_panel_water_c ({row['delta_panel_water_c']:.2f} C) "
                f"> {BASELINE['thermal_delta_c']:.2f} C"
            )
        else:
            predicate = "No primary causal-routing guardrail satisfied"
        rows.append(
            {
                **row.to_dict(),
                "thermal_threshold_c": BASELINE["thermal_delta_c"],
                "thermal_threshold_margin_c": (
                    row["delta_panel_water_c"] - BASELINE["thermal_delta_c"]
                ),
                "triggered_predicate": predicate,
                "guardrail_category": category,
                "prompt_routing": routing,
                "interpretation_limit": (
                    "Hypothesis-level routing outcome; not a verified fault diagnosis"
                ),
            }
        )
    return pd.DataFrame(rows)


def observation_audit(
    evaluation: pd.DataFrame,
    scores: pd.DataFrame,
    squared_error: np.ndarray,
    shares: np.ndarray,
    cluster_labels: np.ndarray,
    routing: pd.DataFrame,
    if_threshold: float,
    ae_threshold: float,
) -> pd.DataFrame:
    union_mask = scores["union_anomaly"].to_numpy(dtype=bool)
    base_columns = [
        column
        for column in ["datetime", "year_month", "season", *FEATURES]
        if column in evaluation.columns
    ]
    audit = evaluation.loc[union_mask, base_columns].reset_index(drop=True)
    union_scores = scores.loc[union_mask].reset_index(drop=True)
    for column in [
        "if_score",
        "ae_score",
        "if_anomaly",
        "ae_anomaly",
        "intersection_anomaly",
        "union_anomaly",
    ]:
        audit[column] = union_scores[column]
    audit["if_threshold"] = if_threshold
    audit["ae_threshold"] = ae_threshold
    audit["if_threshold_excess"] = audit["if_score"] - if_threshold
    audit["ae_threshold_excess"] = audit["ae_score"] - ae_threshold
    audit["branch_provenance"] = branch_provenance(union_scores).to_numpy()
    audit["cluster"] = cluster_labels

    union_error = squared_error[union_mask]
    union_shares = shares[union_mask]
    for idx, feature in enumerate(FEATURES):
        audit[f"ae_sq_error_{feature}"] = union_error[:, idx]
        audit[f"ae_error_share_pct_{feature}"] = 100.0 * union_shares[:, idx]
    audit["ae_dominant_feature"] = np.asarray(FEATURES)[
        np.argmax(union_error, axis=1)
    ]

    route_map = routing.set_index("cluster")
    audit["guardrail_category"] = audit["cluster"].map(
        route_map["guardrail_category"]
    )
    audit["prompt_routing"] = audit["cluster"].map(route_map["prompt_routing"])
    audit["triggered_predicate"] = audit["cluster"].map(
        route_map["triggered_predicate"]
    )
    return audit


def make_figures(
    provenance: pd.DataFrame,
    ae_by_provenance: pd.DataFrame,
    standardized_centroids: pd.DataFrame,
    shap_importance: pd.DataFrame,
    shap_explanation: object,
) -> None:
    figure_dir = OUTPUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(
        provenance["branch_provenance"],
        provenance["flag_count"],
        color=["#2b6f88", "#d17a22", "#6a4c93"],
    )
    ax.set_ylabel("Union-flagged observations")
    ax.set_title("Exact provenance of the Boolean union decision")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "ensemble_union_provenance.png", dpi=180)
    plt.close(fig)

    pivot = ae_by_provenance.pivot(
        index="branch_provenance",
        columns="feature",
        values="aggregate_error_contribution_pct",
    ).reindex(columns=FEATURES)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Share of aggregate squared reconstruction error (%)")
    ax.set_title("Autoencoder reconstruction-error attribution")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="Feature", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "autoencoder_feature_contributions.png", dpi=180)
    plt.close(fig)

    pivot_centers = standardized_centroids.pivot(
        index="cluster",
        columns="feature",
        values="standardized_cluster_center",
    ).reindex(columns=FEATURES)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    image = ax.imshow(pivot_centers.to_numpy(), aspect="auto", cmap="coolwarm")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=25, ha="right")
    ax.set_yticks(range(len(pivot_centers)), [f"Cluster {i}" for i in pivot_centers.index])
    ax.set_title("K-means cluster centers in reference-standardized feature space")
    fig.colorbar(image, ax=ax, label="Standard deviations from reference mean")
    fig.tight_layout()
    fig.savefig(figure_dir / "cluster_standardized_feature_profiles.png", dpi=180)
    plt.close(fig)

    overall = (
        shap_importance.loc[shap_importance["cohort"] == "All explained"]
        .sort_values("mean_absolute_shap", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(overall["feature"], overall["mean_absolute_shap"], color="#3b7ea1")
    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_title("Isolation Forest anomaly-score feature importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "isolation_forest_shap_importance.png", dpi=180)
    plt.close(fig)

    shap = require_shap()
    shap.summary_plot(
        np.asarray(shap_explanation.values),
        np.asarray(shap_explanation.data),
        feature_names=FEATURES,
        show=False,
        max_display=len(FEATURES),
    )
    plt.title("Isolation Forest SHAP summary (fixed evaluation sample)")
    plt.tight_layout()
    plt.savefig(
        figure_dir / "isolation_forest_shap_summary.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()


def main() -> None:
    set_reproducibility()
    require_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    reference, evaluation = load_orlando_periods()
    detector = DetectorBundle().fit(reference)
    scores = detector.score(evaluation).reset_index(drop=True)
    if detector.if_threshold is None or detector.ae_threshold is None:
        raise RuntimeError("Detector thresholds were not fitted.")

    scaled, squared_error, shares = reconstruction_components(detector, evaluation)
    provenance_labels = branch_provenance(scores).to_numpy()
    union_mask = scores["union_anomaly"].to_numpy(dtype=bool)

    shap_importance, shap_local, shap_metadata, shap_explanation = (
        isolation_forest_shap_audit(detector, reference, evaluation, scores)
    )

    provenance = provenance_summary(scores)
    ae_by_provenance = aggregate_ae_contributions(
        squared_error[union_mask],
        shares[union_mask],
        provenance_labels[union_mask],
        "branch_provenance",
    )

    cluster_labels, original_medians, standardized_centroids = fit_union_clusters(
        evaluation, scaled, scores
    )
    routing = routing_audit(original_medians)
    cluster_group_labels = np.asarray([f"Cluster {value}" for value in cluster_labels])
    ae_by_cluster = aggregate_ae_contributions(
        squared_error[union_mask],
        shares[union_mask],
        cluster_group_labels,
        "cluster_group",
    )
    audit = observation_audit(
        evaluation,
        scores,
        squared_error,
        shares,
        cluster_labels,
        routing,
        detector.if_threshold,
        detector.ae_threshold,
    )

    provenance.to_csv(OUTPUT / "ensemble_union_provenance.csv", index=False)
    shap_importance.to_csv(
        OUTPUT / "isolation_forest_shap_global_importance.csv", index=False
    )
    shap_local.to_csv(
        OUTPUT / "isolation_forest_shap_local_audit.csv", index=False
    )
    (OUTPUT / "isolation_forest_shap_metadata.json").write_text(
        json.dumps(shap_metadata, indent=2), encoding="utf-8"
    )
    ae_by_provenance.to_csv(
        OUTPUT / "autoencoder_feature_contributions_by_provenance.csv", index=False
    )
    ae_by_cluster.to_csv(
        OUTPUT / "autoencoder_feature_contributions_by_cluster.csv", index=False
    )
    original_medians.to_csv(OUTPUT / "union_cluster_original_scale_medians.csv", index=False)
    standardized_centroids.to_csv(
        OUTPUT / "cluster_standardized_centroid_explanation.csv", index=False
    )
    routing.to_csv(OUTPUT / "guardrail_routing_audit.csv", index=False)
    audit.to_csv(
        OUTPUT / "observation_level_end_to_end_explanation_audit.csv", index=False
    )
    make_figures(
        provenance,
        ae_by_provenance,
        standardized_centroids,
        shap_importance,
        shap_explanation,
    )

    summary = {
        "reference_observations": len(reference),
        "evaluation_observations": len(evaluation),
        "union_observations": int(union_mask.sum()),
        "features": FEATURES,
        "isolation_forest_attribution": (
            "Permutation SHAP applied to the exact negative score_samples output, using "
            "fixed reference-background and balanced flagged/nonflagged evaluation samples."
        ),
        "isolation_forest_shap_metadata": shap_metadata,
        "autoencoder_attribution": (
            "Exact squared reconstruction-error component for each standardized feature; "
            "the five components sum to five times the reported mean-squared-error score."
        ),
        "ensemble_attribution": (
            "Exact branch provenance for the deterministic Boolean OR; SHAP is not applied "
            "to the union because it is not a learned fusion model."
        ),
        "cluster_attribution": (
            "K-means centers expressed in reference-standardized feature space, supplemented "
            "by original-scale cluster medians."
        ),
        "routing_attribution": (
            "Exact deterministic predicate, threshold margin, hypothesis-level category, "
            "and routing outcome for each cluster."
        ),
        "shap_scope_limit": (
            "The existing SHAP analysis explains only the Isolation Forest branch and must "
            "not be interpreted as explaining autoencoder scores, Boolean union membership, "
            "K-means assignment, or guardrail routing."
        ),
        "fault_label_limit": (
            "The audit explains model and routing behavior but cannot establish physical "
            "fault causes, diagnostic accuracy, or false-positive rates without verified labels."
        ),
    }
    (OUTPUT / "comment8_interpretability_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("ENSEMBLE UNION PROVENANCE")
    print(provenance.round(5).to_string(index=False))
    print("\nISOLATION FOREST SHAP GLOBAL IMPORTANCE")
    print(shap_importance.round(6).to_string(index=False))
    print("\nAUTOENCODER FEATURE CONTRIBUTIONS BY PROVENANCE")
    print(ae_by_provenance.round(5).to_string(index=False))
    print("\nCLUSTER MEDIANS AND RULE ROUTING")
    print(routing.round(5).to_string(index=False))
    print(f"\nOutputs written to: {OUTPUT}")


if __name__ == "__main__":
    main()
