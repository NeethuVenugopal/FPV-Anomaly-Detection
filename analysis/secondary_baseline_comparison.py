"""Reviewer 2 Comment 4: size-matched unsupervised baseline comparison.

This script compares Isolation Forest, the TensorFlow/Keras dense autoencoder,
One-Class SVM, Local Outlier Factor, and the proposed IF-AE union under a common
experimental design.

Important interpretation boundary
---------------------------------
The public data do not contain independently verified normal/fault labels.
Consequently, this script reports flagging proportions, detector agreement,
temporal stability, and computational time.  It does NOT estimate diagnostic
accuracy, sensitivity, specificity, false-positive rate, or fault prevalence.

Run this only after:

    python fpv_revision_pipeline.py

Default run:

    python reviewer2_comment4_baseline_comparison.py

The default 20,000-observation month-balanced fitting subset is used because
exact RBF One-Class SVM fitting can become prohibitively expensive on the full
148,342-observation reference period.  The same subset is used to fit every
comparator.  Thresholds are nevertheless calibrated on the COMPLETE reference
period, and every method is evaluated on the COMPLETE future evaluation period.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from fpv_revision_pipeline import (
    FEATURES,
    SEED,
    KerasDenseAutoencoder,
    set_reproducibility,
)


BASE = Path(__file__).resolve().parent.parent
COMMENT1 = BASE / "outputs" / "comment_1"
OUTPUT = BASE / "outputs" / "secondary_baselines"
REFERENCE_QUANTILE = 0.99
DEFAULT_BENCHMARK_TRAIN_SIZE = 20_000

METHOD_COLUMNS = {
    "Isolation Forest": "isolation_forest",
    "Dense autoencoder": "dense_autoencoder",
    "One-Class SVM": "one_class_svm",
    "Local Outlier Factor": "local_outlier_factor",
    "IF-AE union": "if_ae_union",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-train-size",
        type=int,
        default=DEFAULT_BENCHMARK_TRAIN_SIZE,
        help=(
            "Number of month-balanced reference observations used to fit every "
            "size-matched comparator (default: 20000)."
        ),
    )
    parser.add_argument(
        "--ocsvm-cache-mb",
        type=float,
        default=1024.0,
        help="One-Class SVM kernel-cache size in MB (default: 1024).",
    )
    return parser.parse_args()


def require_inputs() -> None:
    required = [
        COMMENT1 / "harmonized_orlando.csv.gz",
        COMMENT1 / "monthly_data_coverage.csv",
        COMMENT1 / "aggregate_detector_rates.csv",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Run python fpv_revision_pipeline.py first. Missing: "
            + ", ".join(missing)
        )


def load_orlando_periods() -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(
        COMMENT1 / "harmonized_orlando.csv.gz", parse_dates=["datetime"]
    )
    coverage = pd.read_csv(COMMENT1 / "monthly_data_coverage.csv")
    eligibility = coverage["eligible_primary_month"]
    if eligibility.dtype != bool:
        eligibility = eligibility.astype(str).str.lower().eq("true")
    eligible_months = set(
        coverage.loc[
            (coverage["site"] == "Orlando") & eligibility, "year_month"
        ].astype(str)
    )

    reference = data.loc[
        (data["year"] == 2022)
        & data["year_month"].astype(str).isin(eligible_months)
    ].copy()
    evaluation = data.loc[
        (data["year"] >= 2023)
        & data["year_month"].astype(str).isin(eligible_months)
    ].copy()

    reference = reference.sort_values("datetime").reset_index(drop=True)
    evaluation = evaluation.sort_values("datetime").reset_index(drop=True)
    return reference, evaluation


def month_balanced_sample(data: pd.DataFrame, requested_n: int) -> pd.DataFrame:
    """Return a deterministic sample represented across every reference month."""
    if requested_n < 1000:
        raise ValueError("--benchmark-train-size must be at least 1000.")
    if requested_n >= len(data):
        return data.copy().reset_index(drop=True)

    groups = [(str(month), group) for month, group in data.groupby("year_month")]
    groups.sort(key=lambda item: item[0])
    n_months = len(groups)
    base_quota, remainder = divmod(requested_n, n_months)
    samples: list[pd.DataFrame] = []

    for index, (_, group) in enumerate(groups):
        quota = base_quota + (1 if index < remainder else 0)
        quota = min(quota, len(group))
        samples.append(group.sample(n=quota, random_state=SEED + index))

    sample = pd.concat(samples, ignore_index=True)
    if len(sample) < requested_n:
        selected = set(sample["datetime"])
        remaining = data.loc[~data["datetime"].isin(selected)]
        extra = remaining.sample(
            n=min(requested_n - len(sample), len(remaining)),
            random_state=SEED + 10_000,
        )
        sample = pd.concat([sample, extra], ignore_index=True)

    return sample.sort_values("datetime").reset_index(drop=True)


def ae_anomaly_score(
    model: KerasDenseAutoencoder, scaled_values: np.ndarray
) -> np.ndarray:
    reconstruction = model.predict(scaled_values)
    return np.mean((scaled_values - reconstruction) ** 2, axis=1)


def timed_score(function, values: np.ndarray) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    result = np.asarray(function(values), dtype=np.float64)
    return result, time.perf_counter() - started


def fit_and_score(
    train_scaled: np.ndarray,
    reference_scaled: np.ndarray,
    evaluation_scaled: np.ndarray,
    ocsvm_cache_mb: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit four detectors and return scores, thresholds, flags, and runtimes."""
    models = {
        "Isolation Forest": IsolationForest(
            n_estimators=200,
            max_samples="auto",
            contamination="auto",
            random_state=SEED,
            n_jobs=-1,
        ),
        "One-Class SVM": OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=0.01,
            cache_size=ocsvm_cache_mb,
        ),
        "Local Outlier Factor": LocalOutlierFactor(
            n_neighbors=20,
            novelty=True,
            contamination="auto",
            n_jobs=-1,
        ),
    }

    fit_times: dict[str, float] = {}
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(train_scaled)
        fit_times[name] = time.perf_counter() - started

    started = time.perf_counter()
    autoencoder = KerasDenseAutoencoder(input_dim=train_scaled.shape[1], seed=SEED)
    autoencoder.fit(train_scaled)
    fit_times["Dense autoencoder"] = time.perf_counter() - started

    score_functions = {
        "Isolation Forest": lambda x: -models["Isolation Forest"].score_samples(x),
        "Dense autoencoder": lambda x: ae_anomaly_score(autoencoder, x),
        "One-Class SVM": lambda x: -models["One-Class SVM"].score_samples(x),
        "Local Outlier Factor": lambda x: -models[
            "Local Outlier Factor"
        ].score_samples(x),
    }

    reference_scores: dict[str, np.ndarray] = {}
    evaluation_scores: dict[str, np.ndarray] = {}
    score_reference_times: dict[str, float] = {}
    score_evaluation_times: dict[str, float] = {}
    threshold_rows: list[dict] = []
    runtime_rows: list[dict] = []

    for name, function in score_functions.items():
        reference_score, reference_seconds = timed_score(function, reference_scaled)
        evaluation_score, evaluation_seconds = timed_score(function, evaluation_scaled)
        threshold = float(np.quantile(reference_score, REFERENCE_QUANTILE))

        reference_scores[name] = reference_score
        evaluation_scores[name] = evaluation_score
        score_reference_times[name] = reference_seconds
        score_evaluation_times[name] = evaluation_seconds
        threshold_rows.append(
            {
                "method": name,
                "reference_quantile": REFERENCE_QUANTILE,
                "anomaly_score_threshold": threshold,
                "reference_observations_used_for_threshold": len(reference_scaled),
            }
        )
        runtime_rows.append(
            {
                "method": name,
                "fit_seconds": fit_times[name],
                "score_complete_reference_seconds": reference_seconds,
                "score_complete_evaluation_seconds": evaluation_seconds,
                "total_seconds": (
                    fit_times[name] + reference_seconds + evaluation_seconds
                ),
            }
        )

    thresholds = {
        row["method"]: float(row["anomaly_score_threshold"])
        for row in threshold_rows
    }
    flags = pd.DataFrame(
        {
            METHOD_COLUMNS[name]: (
                evaluation_scores[name] > thresholds[name]
            ).astype(int)
            for name in score_functions
        }
    )
    flags[METHOD_COLUMNS["IF-AE union"]] = (
        flags[METHOD_COLUMNS["Isolation Forest"]].astype(bool)
        | flags[METHOD_COLUMNS["Dense autoencoder"]].astype(bool)
    ).astype(int)

    score_frame = pd.DataFrame(
        {
            f"{METHOD_COLUMNS[name]}_score": values
            for name, values in evaluation_scores.items()
        }
    )
    return (
        score_frame,
        pd.DataFrame(threshold_rows),
        flags,
        pd.DataFrame(runtime_rows),
    )


def summarize_rates(flags: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, column in METHOD_COLUMNS.items():
        count = int(flags[column].sum())
        rows.append(
            {
                "method": method,
                "evaluation_observations": len(flags),
                "flag_count": count,
                "flag_rate_pct": 100.0 * count / len(flags),
                "interpretation": "Anomaly-flagging proportion; not diagnostic accuracy",
            }
        )
    return pd.DataFrame(rows)


def pairwise_agreement(flags: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base_methods = list(METHOD_COLUMNS.items())
    for (method_a, column_a), (method_b, column_b) in combinations(base_methods, 2):
        a = flags[column_a].to_numpy(dtype=bool)
        b = flags[column_b].to_numpy(dtype=bool)
        intersection = int((a & b).sum())
        union = int((a | b).sum())
        rows.append(
            {
                "method_a": method_a,
                "method_b": method_b,
                "intersection_count": intersection,
                "union_count": union,
                "jaccard_index": intersection / union if union else np.nan,
                "overall_agreement_pct": 100.0 * (a == b).mean(),
            }
        )
    return pd.DataFrame(rows)


def monthly_summaries(
    evaluation: pd.DataFrame, flags: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = pd.concat(
        [evaluation[["year_month"]].reset_index(drop=True), flags.reset_index(drop=True)],
        axis=1,
    )
    monthly = merged.groupby("year_month", as_index=False).agg(
        observations=("year_month", "size"),
        **{f"{column}_count": (column, "sum") for column in METHOD_COLUMNS.values()},
    )
    for column in METHOD_COLUMNS.values():
        monthly[f"{column}_rate_pct"] = (
            100.0 * monthly[f"{column}_count"] / monthly["observations"]
        )

    stability_rows = []
    for method, column in METHOD_COLUMNS.items():
        values = monthly[f"{column}_rate_pct"].to_numpy(dtype=float)
        mean = float(np.mean(values))
        stability_rows.append(
            {
                "method": method,
                "eligible_evaluation_months": len(values),
                "mean_monthly_flag_rate_pct": mean,
                "std_monthly_flag_rate_pct": float(np.std(values, ddof=1)),
                "minimum_monthly_flag_rate_pct": float(np.min(values)),
                "maximum_monthly_flag_rate_pct": float(np.max(values)),
                "monthly_coefficient_of_variation": (
                    float(np.std(values, ddof=1) / mean) if mean > 0 else np.nan
                ),
            }
        )
    return monthly, pd.DataFrame(stability_rows)


def load_full_reference_proposed_results() -> pd.DataFrame:
    """Preserve the finalized full-reference result separately from the benchmark."""
    aggregate = pd.read_csv(COMMENT1 / "aggregate_detector_rates.csv")
    row = aggregate.loc[
        (aggregate["site"] == "Orlando")
        & (aggregate["setting"] == "Orlando model")
    ]
    if len(row) != 1:
        raise ValueError("Could not identify the finalized Orlando-model aggregate row.")
    row = row.iloc[0]
    return pd.DataFrame(
        [
            {
                "analysis": "Finalized full-reference proposed analysis",
                "method": "Isolation Forest",
                "reference_observations": 148_342,
                "evaluation_observations": int(row["observations"]),
                "flag_count": int(row["if_anomaly_count"]),
                "flag_rate_pct": float(row["if_anomaly_rate_pct"]),
            },
            {
                "analysis": "Finalized full-reference proposed analysis",
                "method": "Dense autoencoder",
                "reference_observations": 148_342,
                "evaluation_observations": int(row["observations"]),
                "flag_count": int(row["ae_anomaly_count"]),
                "flag_rate_pct": float(row["ae_anomaly_rate_pct"]),
            },
            {
                "analysis": "Finalized full-reference proposed analysis",
                "method": "IF-AE intersection",
                "reference_observations": 148_342,
                "evaluation_observations": int(row["observations"]),
                "flag_count": int(row["intersection_anomaly_count"]),
                "flag_rate_pct": float(row["intersection_anomaly_rate_pct"]),
            },
            {
                "analysis": "Finalized full-reference proposed analysis",
                "method": "IF-AE union",
                "reference_observations": 148_342,
                "evaluation_observations": int(row["observations"]),
                "flag_count": int(row["union_anomaly_count"]),
                "flag_rate_pct": float(row["union_anomaly_rate_pct"]),
            },
        ]
    )


def main() -> None:
    args = parse_args()
    set_reproducibility(SEED)
    require_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    reference, evaluation = load_orlando_periods()
    benchmark_train = month_balanced_sample(
        reference, min(args.benchmark_train_size, len(reference))
    )

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(
        benchmark_train[FEATURES].to_numpy(dtype=np.float64)
    )
    reference_scaled = scaler.transform(reference[FEATURES].to_numpy(dtype=np.float64))
    evaluation_scaled = scaler.transform(
        evaluation[FEATURES].to_numpy(dtype=np.float64)
    )

    scores, thresholds, flags, runtimes = fit_and_score(
        train_scaled,
        reference_scaled,
        evaluation_scaled,
        args.ocsvm_cache_mb,
    )
    rates = summarize_rates(flags)
    agreement = pairwise_agreement(flags)
    monthly, stability = monthly_summaries(evaluation, flags)
    finalized = load_full_reference_proposed_results()

    training_months = (
        benchmark_train.groupby("year_month")
        .size()
        .rename("training_observations")
        .reset_index()
    )
    audit = evaluation[["datetime", "year_month"]].reset_index(drop=True)
    audit = pd.concat([audit, scores, flags], axis=1)

    finalized.to_csv(OUTPUT / "finalized_full_reference_branch_results.csv", index=False)
    training_months.to_csv(OUTPUT / "benchmark_training_month_counts.csv", index=False)
    thresholds.to_csv(OUTPUT / "benchmark_thresholds.csv", index=False)
    rates.to_csv(OUTPUT / "baseline_comparison_rates.csv", index=False)
    agreement.to_csv(OUTPUT / "pairwise_detector_agreement.csv", index=False)
    monthly.to_csv(OUTPUT / "monthly_baseline_rates.csv", index=False)
    stability.to_csv(OUTPUT / "monthly_rate_stability.csv", index=False)
    runtimes.to_csv(OUTPUT / "runtime_seconds.csv", index=False)
    audit.to_csv(OUTPUT / "observation_level_baseline_audit.csv.gz", index=False)

    run_summary = {
        "analysis": "Reviewer 2 Comment 4 size-matched unsupervised baseline comparison",
        "random_seed": SEED,
        "features": FEATURES,
        "reference_observations": len(reference),
        "benchmark_fit_observations": len(benchmark_train),
        "evaluation_observations": len(evaluation),
        "reference_threshold_quantile": REFERENCE_QUANTILE,
        "methods": list(METHOD_COLUMNS),
        "one_class_svm": {
            "kernel": "rbf",
            "gamma": "scale",
            "nu": 0.01,
            "cache_size_mb": args.ocsvm_cache_mb,
        },
        "local_outlier_factor": {
            "n_neighbors": 20,
            "novelty": True,
        },
        "comparison_design": (
            "All benchmark detectors fitted on the same deterministic month-balanced "
            "reference subset; thresholds calibrated on the complete reference; "
            "evaluation performed on the complete future period."
        ),
        "interpretation_limit": (
            "No verified fault labels are available. Results do not establish diagnostic "
            "accuracy, false-positive rate, or statistically significant superiority."
        ),
    }
    (OUTPUT / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )

    print("FINALIZED FULL-REFERENCE PROPOSED ANALYSIS")
    print(finalized.round(5).to_string(index=False))
    print("\nSIZE-MATCHED BASELINE COMPARISON")
    print(rates.round(5).to_string(index=False))
    print("\nPAIRWISE AGREEMENT WITH THE PROPOSED UNION")
    print(
        agreement.loc[
            (agreement["method_a"] == "IF-AE union")
            | (agreement["method_b"] == "IF-AE union")
        ].round(5).to_string(index=False)
    )
    print("\nMONTHLY RATE STABILITY")
    print(stability.round(5).to_string(index=False))
    print("\nCOMPUTATIONAL TIME")
    print(runtimes.round(3).to_string(index=False))
    print(
        "\nINTERPRETATION LIMIT: These are anomaly-flagging, agreement, temporal "
        "stability, and runtime results—not diagnostic accuracy or verified fault prevalence."
    )
    print(f"\nOutputs written to: {OUTPUT}")


if __name__ == "__main__":
    main()
