"""Reviewer 1 Comment 3: hydro-thermal guardrail sensitivity.

The guardrails in this script do not create anomaly flags. They are applied only
after the fixed 99th-percentile union detector and K-means clustering. Results are
hypothesis-routing outcomes, not verified fault labels. PCR is not recalculated
because the superseded LLM experiment was withdrawn after reclustering.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from detector_branch_threshold_analysis import load_orlando_periods, require_inputs
from fpv_revision_pipeline import DetectorBundle, FEATURES, SEED, set_reproducibility


BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "outputs" / "guardrail_sensitivity"

THERMAL_DELTA_VALUES = (10.0, 15.0, 20.0)
NOMINAL_POA_VALUES = (100.0, 200.0, 300.0, 600.0)
NOMINAL_DELTA_VALUES = (3.0, 5.0, 7.0)

BASELINE = {
    "thermal_delta_c": 15.0,
    "nominal_poa_wm2": 200.0,
    "nominal_abs_delta_c": 5.0,
}


def classify_centroid(
    row: pd.Series,
    *,
    thermal_delta_c: float,
    nominal_poa_wm2: float,
    nominal_abs_delta_c: float,
) -> tuple[str, str]:
    """Return a hypothesis-level category and a conservative routing action."""
    if row["delta_panel_water_c"] > thermal_delta_c:
        return "Thermal-separation candidate", "Constrained diagnostic prompt"
    if (
        row["poa_wm2"] >= nominal_poa_wm2
        and row["ambient_temp_c"] > row["panel_temp_c"]
    ):
        return "Sensor-inversion candidate", "Sensor-quality review"
    if (
        row["poa_wm2"] >= nominal_poa_wm2
        and abs(row["delta_panel_water_c"]) <= nominal_abs_delta_c
        and row["panel_temp_c"] >= row["ambient_temp_c"]
    ):
        return "Physics-nominal cooling proxy", "No causal maintenance prompt"
    return "Unresolved statistical deviation", "Expert review"


def fit_union_clusters() -> tuple[pd.DataFrame, pd.DataFrame]:
    reference, evaluation = load_orlando_periods()
    detector = DetectorBundle().fit(reference)
    scored = detector.score(evaluation)
    union_mask = scored["union_anomaly"].to_numpy(dtype=bool)
    scaled = detector.scaler.transform(evaluation[FEATURES].to_numpy(dtype=np.float64))

    selected = evaluation.loc[union_mask].reset_index(drop=True)
    labels = KMeans(n_clusters=3, random_state=SEED, n_init=20).fit_predict(
        scaled[union_mask]
    )
    selected["cluster"] = labels
    centroids = selected.groupby("cluster", as_index=False)[FEATURES].median()
    counts = selected.groupby("cluster").size().rename("cluster_observations").reset_index()
    centroids = centroids.merge(counts, on="cluster", how="left")
    return selected, centroids


def make_setting(
    factor: str,
    value: float,
) -> dict[str, float | str]:
    settings: dict[str, float | str] = {"factor_varied": factor, **BASELINE}
    settings[factor] = value
    return settings


def centroid_sensitivity(centroids: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    settings = []
    for value in THERMAL_DELTA_VALUES:
        settings.append(make_setting("thermal_delta_c", value))
    for value in NOMINAL_POA_VALUES:
        settings.append(make_setting("nominal_poa_wm2", value))
    for value in NOMINAL_DELTA_VALUES:
        settings.append(make_setting("nominal_abs_delta_c", value))

    rows = []
    for setting_id, setting in enumerate(settings, start=1):
        parameters = {
            key: float(setting[key])
            for key in BASELINE
        }
        for _, centroid in centroids.iterrows():
            category, routing = classify_centroid(centroid, **parameters)
            rows.append(
                {
                    "setting_id": setting_id,
                    "factor_varied": setting["factor_varied"],
                    "varied_value": setting[str(setting["factor_varied"])],
                    **parameters,
                    "cluster": int(centroid["cluster"]),
                    "cluster_observations": int(centroid["cluster_observations"]),
                    "poa_wm2": centroid["poa_wm2"],
                    "panel_temp_c": centroid["panel_temp_c"],
                    "delta_panel_water_c": centroid["delta_panel_water_c"],
                    "ambient_temp_c": centroid["ambient_temp_c"],
                    "rh_pct": centroid["rh_pct"],
                    "guardrail_category": category,
                    "prompt_routing": routing,
                }
            )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(
            ["setting_id", "factor_varied", "varied_value", "prompt_routing"],
            as_index=False,
        )
        .agg(clusters=("cluster", "size"), observations=("cluster_observations", "sum"))
    )
    return detail, summary


def observation_thermal_sensitivity(selected: pd.DataFrame) -> pd.DataFrame:
    rows = []
    denominator = len(selected)
    for delta_cut in THERMAL_DELTA_VALUES:
        flag = selected["delta_panel_water_c"].gt(delta_cut)
        count = int(flag.sum())
        rows.append(
            {
                "thermal_delta_c": delta_cut,
                "union_observations": denominator,
                "thermal_candidate_count": count,
                "thermal_candidate_pct_of_union": 100.0 * count / denominator,
            }
        )
    return pd.DataFrame(rows)


def nominal_proxy_sensitivity(selected: pd.DataFrame) -> pd.DataFrame:
    rows = []
    denominator = len(selected)
    for poa_cut in NOMINAL_POA_VALUES:
        for delta_tolerance in NOMINAL_DELTA_VALUES:
            proxy = (
                selected["poa_wm2"].ge(poa_cut)
                & selected["delta_panel_water_c"].abs().le(delta_tolerance)
                & selected["panel_temp_c"].ge(selected["ambient_temp_c"])
            )
            count = int(proxy.sum())
            rows.append(
                {
                    "nominal_poa_wm2": poa_cut,
                    "nominal_abs_delta_c": delta_tolerance,
                    "union_observations": denominator,
                    "physics_nominal_proxy_count": count,
                    "physics_nominal_proxy_pct_of_union": 100.0 * count / denominator,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    set_reproducibility()
    require_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    selected, centroids = fit_union_clusters()
    detail, routing_summary = centroid_sensitivity(centroids)
    thermal = observation_thermal_sensitivity(selected)
    nominal = nominal_proxy_sensitivity(selected)

    baseline_detail = detail.loc[
        (detail["factor_varied"] == "thermal_delta_c")
        & detail["varied_value"].eq(BASELINE["thermal_delta_c"])
    ].copy()
    baseline_detail["thermal_delta_margin_c"] = (
        baseline_detail["delta_panel_water_c"] - BASELINE["thermal_delta_c"]
    )

    centroids.to_csv(OUTPUT / "union_cluster_centroids.csv", index=False)
    detail.to_csv(OUTPUT / "cluster_label_and_routing_sensitivity.csv", index=False)
    routing_summary.to_csv(OUTPUT / "routing_summary_by_setting.csv", index=False)
    thermal.to_csv(OUTPUT / "observation_level_thermal_sensitivity.csv", index=False)
    nominal.to_csv(OUTPUT / "physics_nominal_proxy_sensitivity.csv", index=False)
    baseline_detail.to_csv(OUTPUT / "baseline_centroid_threshold_margins.csv", index=False)

    summary = {
        "union_observations": len(selected),
        "baseline_guardrail_settings": BASELINE,
        "interpretation": (
            "Guardrails change only hypothesis labels and prompt routing; anomaly flags and "
            "clusters are fixed before this sensitivity analysis."
        ),
        "sensor_uncertainty_limit": (
            "The supplied OEDI metadata identifies channels and units but provides no sensor "
            "accuracy, calibration uncertainty, or installation-contact uncertainty. No formal "
            "measurement-uncertainty propagation is therefore claimed."
        ),
        "pcr_limit": (
            "PCR is not recalculated because the superseded four-cluster LLM experiment was "
            "withdrawn. Any future PCR requires a new preregistered prompt and expert-scoring study."
        ),
        "fault_label_limit": (
            "All categories are hypothesis-level routing labels, not confirmed fault diagnoses."
        ),
    }
    (OUTPUT / "guardrail_sensitivity_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("UNION CLUSTER CENTROIDS")
    print(centroids.round(3).to_string(index=False))
    print("\nCLUSTER LABEL AND ROUTING SENSITIVITY")
    print(
        detail[
            [
                "factor_varied",
                "varied_value",
                "cluster",
                "cluster_observations",
                "guardrail_category",
                "prompt_routing",
            ]
        ].to_string(index=False)
    )
    print("\nOBSERVATION-LEVEL THERMAL-CANDIDATE SENSITIVITY")
    print(thermal.round(3).to_string(index=False))
    print("\nPHYSICS-NOMINAL PROXY SENSITIVITY (NOT A FALSE-POSITIVE RATE)")
    print(nominal.round(3).to_string(index=False))
    print(f"\nOutputs written to: {OUTPUT}")


if __name__ == "__main__":
    main()
