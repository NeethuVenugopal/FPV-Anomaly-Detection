"""Reviewer 1 Comment 7: cluster selection and robustness evidence.

The analysis compares K-means solutions across small detector-threshold changes,
random initializations, and two alternative clustering methods. Cluster outputs
remain statistical operating regimes and are not verified physical fault labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import Birch, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from detector_branch_threshold_analysis import flags_from_scores, load_orlando_periods, require_inputs
from fpv_revision_pipeline import DetectorBundle, FEATURES, SEED, set_reproducibility


BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "outputs" / "cluster_robustness"
QUANTILES = (0.975, 0.99, 0.995)
K_VALUES = tuple(range(2, 7))
SEEDS = (42, 43, 44, 45, 46)
SILHOUETTE_SAMPLE_LIMIT = 5000


def safe_silhouette(values: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2 or len(values) <= len(np.unique(labels)):
        return float("nan")
    sample_size = min(SILHOUETTE_SAMPLE_LIMIT, len(values))
    kwargs = {"sample_size": sample_size, "random_state": SEED} if sample_size < len(values) else {}
    return float(silhouette_score(values, labels, **kwargs))


def choose_kmeans_k(values: np.ndarray) -> tuple[int, pd.DataFrame]:
    rows = []
    for k in K_VALUES:
        model = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit(values)
        rows.append(
            {
                "k": k,
                "silhouette_score": safe_silhouette(values, model.labels_),
                "inertia": float(model.inertia_),
            }
        )
    table = pd.DataFrame(rows)
    chosen_k = int(table.loc[table["silhouette_score"].idxmax(), "k"])
    return chosen_k, table


def seed_stability(values: np.ndarray, k: int) -> tuple[float, float]:
    labels = [
        KMeans(n_clusters=k, random_state=seed, n_init=20).fit_predict(values)
        for seed in SEEDS
    ]
    scores = [
        adjusted_rand_score(labels[i], labels[j])
        for i in range(len(labels))
        for j in range(i + 1, len(labels))
    ]
    return float(np.mean(scores)), float(np.min(scores))


def original_scale_centroids(
    frame: pd.DataFrame, labels: np.ndarray, setting: str, method: str
) -> pd.DataFrame:
    selected = frame.copy().reset_index(drop=True)
    selected["cluster"] = labels
    medians = selected.groupby("cluster", as_index=False)[FEATURES].median()
    counts = selected.groupby("cluster").size().rename("cluster_observations").reset_index()
    medians = medians.merge(counts, on="cluster", how="left")
    medians.insert(0, "method", method)
    medians.insert(0, "setting", setting)
    return medians


def matched_centroid_distance(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) != len(b):
        return float("nan"), float("nan")
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(distances)
    matched = distances[rows, cols]
    return float(np.mean(matched)), float(np.max(matched))


def threshold_robustness(
    reference_scores: pd.DataFrame,
    evaluation_scores: pd.DataFrame,
    evaluation: pd.DataFrame,
    scaled_evaluation: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selections = []
    curves = []
    centroids = []
    fitted = {}

    for quantile in QUANTILES:
        if_cut = float(reference_scores["if_score"].quantile(quantile))
        ae_cut = float(reference_scores["ae_score"].quantile(quantile))
        flags = flags_from_scores(evaluation_scores, if_cut, ae_cut)
        mask = flags["union_anomaly"].to_numpy(dtype=bool)
        values = scaled_evaluation[mask]
        frame = evaluation.loc[mask, FEATURES].reset_index(drop=True)

        chosen_k, curve = choose_kmeans_k(values)
        model = KMeans(n_clusters=chosen_k, random_state=SEED, n_init=20).fit(values)
        mean_ari, min_ari = seed_stability(values, chosen_k)
        setting = f"q={quantile:.3f}"
        curve.insert(0, "union_observations", len(values))
        curve.insert(0, "reference_quantile", quantile)
        curves.append(curve)
        centroids.append(original_scale_centroids(frame, model.labels_, setting, "K-means"))
        selections.append(
            {
                "reference_quantile": quantile,
                "if_threshold": if_cut,
                "ae_threshold": ae_cut,
                "union_observations": len(values),
                "selected_k": chosen_k,
                "selected_silhouette": float(
                    curve.loc[curve["k"] == chosen_k, "silhouette_score"].iloc[0]
                ),
                "mean_pairwise_seed_ari": mean_ari,
                "minimum_pairwise_seed_ari": min_ari,
            }
        )
        fitted[quantile] = {"mask": mask, "model": model, "values": values}

    baseline = fitted[0.99]
    comparisons = []
    for quantile in QUANTILES:
        current = fitted[quantile]
        common_mask = baseline["mask"] & current["mask"]
        common_values = scaled_evaluation[common_mask]
        baseline_labels = baseline["model"].predict(common_values)
        current_labels = current["model"].predict(common_values)
        mean_distance, max_distance = matched_centroid_distance(
            baseline["model"].cluster_centers_, current["model"].cluster_centers_
        )
        comparisons.append(
            {
                "comparison": f"q=0.990 vs q={quantile:.3f}",
                "common_observations": len(common_values),
                "baseline_k": baseline["model"].n_clusters,
                "comparison_k": current["model"].n_clusters,
                "common_observation_ari": adjusted_rand_score(
                    baseline_labels, current_labels
                ),
                "mean_matched_centroid_distance_standardized": mean_distance,
                "maximum_matched_centroid_distance_standardized": max_distance,
            }
        )

    return (
        pd.DataFrame(selections),
        pd.concat(curves, ignore_index=True),
        pd.concat(centroids, ignore_index=True),
        pd.DataFrame(comparisons),
    )


def alternative_methods(
    values: np.ndarray, frame: pd.DataFrame, k: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    kmeans = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit(values)
    base_labels = kmeans.labels_

    gmm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        random_state=SEED,
        n_init=5,
        reg_covar=1e-6,
    ).fit(values)
    gmm_labels = gmm.predict(values)

    birch = Birch(n_clusters=k, threshold=0.5).fit(values)
    birch_labels = birch.labels_

    rows = []
    for method, labels in (
        ("K-means", base_labels),
        ("Gaussian mixture", gmm_labels),
        ("BIRCH", birch_labels),
    ):
        rows.append(
            {
                "method": method,
                "observations": len(values),
                "clusters": len(np.unique(labels)),
                "silhouette_score": safe_silhouette(values, labels),
                "ari_vs_kmeans": 1.0
                if method == "K-means"
                else adjusted_rand_score(base_labels, labels),
                "minimum_cluster_size": int(pd.Series(labels).value_counts().min()),
                "maximum_cluster_size": int(pd.Series(labels).value_counts().max()),
            }
        )

    gmm_label_sets = [
        GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=seed,
            n_init=5,
            reg_covar=1e-6,
        )
        .fit(values)
        .predict(values)
        for seed in SEEDS
    ]
    gmm_aris = [
        adjusted_rand_score(gmm_label_sets[i], gmm_label_sets[j])
        for i in range(len(gmm_label_sets))
        for j in range(i + 1, len(gmm_label_sets))
    ]
    rows[1]["mean_pairwise_seed_ari"] = float(np.mean(gmm_aris))
    rows[1]["minimum_pairwise_seed_ari"] = float(np.min(gmm_aris))
    kmeans_mean, kmeans_min = seed_stability(values, k)
    rows[0]["mean_pairwise_seed_ari"] = kmeans_mean
    rows[0]["minimum_pairwise_seed_ari"] = kmeans_min
    rows[2]["mean_pairwise_seed_ari"] = np.nan
    rows[2]["minimum_pairwise_seed_ari"] = np.nan

    centroid_tables = [
        original_scale_centroids(frame, base_labels, "q=0.990", "K-means"),
        original_scale_centroids(frame, gmm_labels, "q=0.990", "Gaussian mixture"),
        original_scale_centroids(frame, birch_labels, "q=0.990", "BIRCH"),
    ]

    gmm_selection = []
    birch_selection = []
    for candidate_k in K_VALUES:
        candidate_gmm = GaussianMixture(
            n_components=candidate_k,
            covariance_type="full",
            random_state=SEED,
            n_init=5,
            reg_covar=1e-6,
        ).fit(values)
        candidate_gmm_labels = candidate_gmm.predict(values)
        gmm_selection.append(
            {
                "k": candidate_k,
                "bic": float(candidate_gmm.bic(values)),
                "aic": float(candidate_gmm.aic(values)),
                "silhouette_score": safe_silhouette(values, candidate_gmm_labels),
            }
        )
        candidate_birch_labels = Birch(
            n_clusters=candidate_k, threshold=0.5
        ).fit_predict(values)
        birch_selection.append(
            {
                "k": candidate_k,
                "silhouette_score": safe_silhouette(values, candidate_birch_labels),
            }
        )

    return (
        pd.DataFrame(rows),
        pd.concat(centroid_tables, ignore_index=True),
        pd.DataFrame(gmm_selection),
        pd.DataFrame(birch_selection),
    )


def main() -> None:
    set_reproducibility()
    require_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    reference, evaluation = load_orlando_periods()
    detector = DetectorBundle().fit(reference)
    reference_scores = detector.score(reference)
    evaluation_scores = detector.score(evaluation)
    scaled_evaluation = detector.scaler.transform(
        evaluation[FEATURES].to_numpy(dtype=np.float64)
    )

    selections, curves, threshold_centroids, common = threshold_robustness(
        reference_scores, evaluation_scores, evaluation, scaled_evaluation
    )

    baseline_flags = flags_from_scores(
        evaluation_scores,
        float(reference_scores["if_score"].quantile(0.99)),
        float(reference_scores["ae_score"].quantile(0.99)),
    )
    baseline_mask = baseline_flags["union_anomaly"].to_numpy(dtype=bool)
    baseline_values = scaled_evaluation[baseline_mask]
    baseline_frame = evaluation.loc[baseline_mask, FEATURES].reset_index(drop=True)
    baseline_k = int(
        selections.loc[selections["reference_quantile"] == 0.99, "selected_k"].iloc[0]
    )
    alternatives, alternative_centroids, gmm_selection, birch_selection = alternative_methods(
        baseline_values, baseline_frame, baseline_k
    )

    selections.to_csv(OUTPUT / "threshold_cluster_selection.csv", index=False)
    curves.to_csv(OUTPUT / "threshold_kmeans_silhouette_curves.csv", index=False)
    threshold_centroids.to_csv(OUTPUT / "threshold_cluster_centroids.csv", index=False)
    common.to_csv(OUTPUT / "threshold_common_observation_stability.csv", index=False)
    alternatives.to_csv(OUTPUT / "alternative_method_comparison.csv", index=False)
    alternative_centroids.to_csv(OUTPUT / "alternative_method_centroids.csv", index=False)
    gmm_selection.to_csv(OUTPUT / "gmm_model_selection.csv", index=False)
    birch_selection.to_csv(OUTPUT / "birch_model_selection.csv", index=False)

    summary = {
        "features": FEATURES,
        "feature_scaling": "StandardScaler fitted on the 2022 Orlando operational reference",
        "power_used": False,
        "kmeans_n_init": 20,
        "random_seed": SEED,
        "threshold_quantiles": QUANTILES,
        "candidate_k": K_VALUES,
        "silhouette_sampling_limit": SILHOUETTE_SAMPLE_LIMIT,
        "interpretation_limit": (
            "Cluster stability describes statistical regime reproducibility and does not "
            "verify physical fault causes."
        ),
    }
    (OUTPUT / "comment7_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("THRESHOLD-LEVEL CLUSTER SELECTION")
    print(selections.round(5).to_string(index=False))
    print("\nCOMMON-OBSERVATION STABILITY AGAINST q=0.990")
    print(common.round(5).to_string(index=False))
    print("\nALTERNATIVE-METHOD COMPARISON AT q=0.990")
    print(alternatives.round(5).to_string(index=False))
    print("\nGMM MODEL SELECTION")
    print(gmm_selection.round(5).to_string(index=False))
    print("\nBIRCH MODEL SELECTION")
    print(birch_selection.round(5).to_string(index=False))
    print(f"\nOutputs written to: {OUTPUT}")


if __name__ == "__main__":
    main()
