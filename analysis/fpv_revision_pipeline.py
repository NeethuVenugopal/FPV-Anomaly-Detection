from __future__ import annotations

import json
import os
import random
import zipfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-fpv")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


SEED = 42
DAYLIGHT_POA = 50.0
MIN_VALID_PANEL_SENSORS = 8
MIN_RAW_MONTH_COVERAGE_PCT = 90.0
MIN_CORE_SENSOR_AVAILABILITY_PCT = 80.0
FEATURES = ["poa_wm2", "panel_temp_c", "delta_panel_water_c", "ambient_temp_c", "rh_pct"]
AUTOENCODER_HIDDEN_UNITS = (4, 2, 4)
AUTOENCODER_LATENT_DIM = 2
AUTOENCODER_LEARNING_RATE = 1e-3
AUTOENCODER_BATCH_SIZE = 256
AUTOENCODER_MAX_EPOCHS = 50
AUTOENCODER_PATIENCE = 5
AUTOENCODER_VALIDATION_FRACTION = 0.1

ROOT = Path(__file__).resolve().parent.parent
UPLOAD = ROOT / "upload"
OUTPUT = ROOT / "outputs" / "comment_1"

SITE_CONFIG = {
    "Orlando": {
        "archive": UPLOAD / "FPV_Orlando_FL_data (1).zip",
        "panels": [
            "SEPTMA", "SEPTMB", "SEPTMC", "NEPTMA", "NEPTMB", "NEPTMC",
            "MDPTMA", "MDPTMB", "MDPTMC", "NWPTMA", "NWPTMB", "NWPTMC",
            "SWPTMA", "SWPTMB", "SWPTMC",
        ],
        "poa": ["POAIR1", "POAIR2", "POAIR3"],
        "water": "WTM0_3",
        "ambient": "FAMBTM",
        "rh": "FPV_RH",
        "power": "INVPWR",
        "power_to_kw": 0.001,
        "ac_rating_kw": 27.6,
        "timezone": "America/New_York",
    },
    "Windsor": {
        "archive": UPLOAD / "FPV_Windsor_CA_data (1).zip",
        "panels": [
            "NWPTMA", "NWPTMB", "NWPTMC", "NOPTMA", "NOPTMB", "NOPTMC",
            "NEPTMA", "NEPTMB", "NEPTMC", "MDPTMA", "MDPTMB", "MDPTMC",
            "SOPTMA", "SOPTMB", "SOPTMC",
        ],
        "poa": ["FPAIRR"],
        "water": "WTM1_0",
        "ambient": "FPVDBT",
        "rh": "FPV_RH",
        "power": "INVACP",
        "power_to_kw": 1.0,
        "ac_rating_kw": 1500.0,
        "timezone": "America/Los_Angeles",
    },
}


def set_reproducibility(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def require_tensorflow():
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "TensorFlow is required for the formal Keras autoencoder. "
            "Install the project requirements with: uv pip install -r requirements.txt"
        ) from exc
    return tf


class KerasDenseAutoencoder:
    """Deterministic, compressive 5-4-2-4-5 dense autoencoder."""

    def __init__(self, input_dim: int, seed: int = SEED) -> None:
        self.input_dim = int(input_dim)
        self.seed = int(seed)
        self.model = None
        self.encoder = None
        self.history_: dict[str, list[float]] = {}
        self.n_iter_: int = 0
        self.loss_: float = float("nan")
        self.val_loss_: float = float("nan")
        self._build()

    def _build(self) -> None:
        tf = require_tensorflow()
        tf.keras.utils.set_random_seed(self.seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except (AttributeError, RuntimeError):
            pass

        inputs = tf.keras.Input(shape=(self.input_dim,), name="operational_features")
        encoded = tf.keras.layers.Dense(
            AUTOENCODER_HIDDEN_UNITS[0], activation="relu", name="encoder_dense"
        )(inputs)
        latent = tf.keras.layers.Dense(
            AUTOENCODER_LATENT_DIM, activation="relu", name="latent_bottleneck"
        )(encoded)
        decoded = tf.keras.layers.Dense(
            AUTOENCODER_HIDDEN_UNITS[2], activation="relu", name="decoder_dense"
        )(latent)
        outputs = tf.keras.layers.Dense(
            self.input_dim, activation="linear", name="reconstruction"
        )(decoded)

        self.model = tf.keras.Model(inputs=inputs, outputs=outputs, name="fpv_dense_autoencoder")
        self.encoder = tf.keras.Model(inputs=inputs, outputs=latent, name="fpv_encoder")
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=AUTOENCODER_LEARNING_RATE),
            loss="mse",
        )

    def fit(self, values: np.ndarray) -> "KerasDenseAutoencoder":
        tf = require_tensorflow()
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected a 2-D array with {self.input_dim} features; got {values.shape}."
            )
        if len(values) < 20:
            raise ValueError("At least 20 reference observations are required for autoencoder fitting.")

        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(values))
        validation_n = max(1, int(round(len(values) * AUTOENCODER_VALIDATION_FRACTION)))
        validation_idx = order[:validation_n]
        training_idx = order[validation_n:]
        training_values = values[training_idx]
        validation_values = values[validation_idx]

        callback = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=AUTOENCODER_PATIENCE,
            restore_best_weights=True,
        )
        history = self.model.fit(
            training_values,
            training_values,
            validation_data=(validation_values, validation_values),
            epochs=AUTOENCODER_MAX_EPOCHS,
            batch_size=AUTOENCODER_BATCH_SIZE,
            shuffle=True,
            callbacks=[callback],
            verbose=0,
        )
        self.history_ = {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        }
        self.n_iter_ = len(self.history_.get("loss", []))
        self.loss_ = float(self.history_["loss"][-1])
        self.val_loss_ = float(self.history_["val_loss"][-1])
        return self

    def predict(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        return np.asarray(
            self.model.predict(values, batch_size=4096, verbose=0), dtype=np.float64
        )

    def save(self, path: Path) -> None:
        self.model.save(path)


def read_archive(config: dict) -> pd.DataFrame:
    usecols = (
        ["DAY", "HOUR"]
        + config["panels"]
        + config["poa"]
        + [config["water"], config["ambient"], config["rh"], config["power"]]
    )
    with zipfile.ZipFile(config["archive"]) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"Expected one CSV in {config['archive']}; found {members}")
        with archive.open(members[0]) as stream:
            return pd.read_csv(stream, usecols=usecols, low_memory=False)


def valid_range(frame: pd.DataFrame, lower: float, upper: float) -> pd.DataFrame:
    return frame.where(frame.ge(lower) & frame.le(upper))


def clean_site(site: str, config: dict) -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    raw = read_archive(config)
    raw_count = len(raw)

    timestamp = pd.to_datetime(
        raw["DAY"].astype("Int64").astype(str) + " " + raw["HOUR"].astype(str),
        format="%Y%j %H:%M:%S",
        errors="coerce",
    )
    invalid_timestamp_count = int(timestamp.isna().sum())
    raw = raw.loc[timestamp.notna()].copy()
    raw["datetime"] = timestamp.loc[timestamp.notna()]
    duplicate_timestamp_count = int(raw.duplicated("datetime").sum())
    raw = raw.drop_duplicates("datetime", keep="first").sort_values("datetime")

    numeric_columns = (
        config["panels"]
        + config["poa"]
        + [config["water"], config["ambient"], config["rh"], config["power"]]
    )
    for column in numeric_columns:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    sentinel_cell_count = int(sum((raw[column].abs() >= 32000).sum() for column in numeric_columns))
    raw[numeric_columns] = raw[numeric_columns].mask(raw[numeric_columns].abs() >= 32000)

    panel_values = valid_range(raw[config["panels"]], -40.0, 100.0)
    panel_valid_count = panel_values.notna().sum(axis=1)
    panel_temperature = panel_values.median(axis=1, skipna=True)

    poa_values = valid_range(raw[config["poa"]], -5.0, 1500.0).clip(lower=0.0)
    poa_valid_count = poa_values.notna().sum(axis=1)
    poa = poa_values.median(axis=1, skipna=True)

    water = raw[config["water"]].where(raw[config["water"]].between(-5.0, 50.0))
    ambient = raw[config["ambient"]].where(raw[config["ambient"]].between(-40.0, 60.0))
    humidity = raw[config["rh"]].where(raw[config["rh"]].between(0.0, 100.0))
    power_kw = raw[config["power"]] * config["power_to_kw"]
    power_normalized = power_kw / config["ac_rating_kw"]

    harmonized = pd.DataFrame(
        {
            "site": site,
            "datetime": raw["datetime"],
            "poa_wm2": poa,
            "panel_temp_c": panel_temperature,
            "water_temp_c": water,
            "delta_panel_water_c": panel_temperature - water,
            "ambient_temp_c": ambient,
            "rh_pct": humidity,
            "power_kw": power_kw,
            "power_normalized": power_normalized,
            "valid_panel_sensor_count": panel_valid_count,
            "valid_poa_sensor_count": poa_valid_count,
        }
    )

    panel_stage = panel_valid_count >= MIN_VALID_PANEL_SENSORS
    poa_stage = panel_stage & (poa_valid_count >= 1)
    water_stage = poa_stage & water.notna()
    ambient_stage = water_stage & ambient.notna()
    humidity_stage = ambient_stage & humidity.notna()
    daylight_stage = humidity_stage & (poa >= DAYLIGHT_POA)

    flow = {
        "site": site,
        "raw_rows": raw_count,
        "invalid_timestamp_rows": invalid_timestamp_count,
        "duplicate_timestamp_rows": duplicate_timestamp_count,
        "unique_timestamp_rows": len(raw),
        "sentinel_cells_replaced": sentinel_cell_count,
        "rows_with_at_least_8_valid_panel_sensors": int(panel_stage.sum()),
        "rows_with_valid_poa": int(poa_stage.sum()),
        "rows_with_valid_water_temperature": int(water_stage.sum()),
        "rows_with_valid_ambient_temperature": int(ambient_stage.sum()),
        "rows_with_valid_relative_humidity": int(humidity_stage.sum()),
        "final_operational_rows_poa_ge_50": int(daylight_stage.sum()),
    }

    invalid_counts = []
    for column in config["panels"] + config["poa"] + [config["water"], config["ambient"], config["rh"]]:
        invalid_counts.append(
            {
                "site": site,
                "raw_column": column,
                "missing_or_invalid_after_qc": int(raw[column].isna().sum()),
            }
        )

    harmonized = harmonized.loc[daylight_stage].reset_index(drop=True)
    harmonized["year"] = harmonized["datetime"].dt.year
    harmonized["month"] = harmonized["datetime"].dt.month
    harmonized["year_month"] = harmonized["datetime"].dt.to_period("M").astype(str)
    harmonized["season"] = harmonized["month"].map(
        {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
    )

    raw_period = raw["datetime"].dt.to_period("M")
    full_month_index = pd.period_range(raw_period.min(), raw_period.max(), freq="M")
    monthly_raw = raw_period.value_counts().sort_index().reindex(full_month_index, fill_value=0).rename("raw_rows")
    monthly_core = (
        pd.Series(humidity_stage.to_numpy(dtype=int), index=raw_period)
        .groupby(level=0)
        .sum()
        .reindex(full_month_index, fill_value=0)
        .rename("core_valid_rows")
    )
    monthly_valid = (
        harmonized["datetime"].dt.to_period("M").value_counts().sort_index()
        .reindex(full_month_index, fill_value=0)
        .rename("valid_operational_rows")
    )
    monthly = pd.concat([monthly_raw, monthly_core, monthly_valid], axis=1).reset_index(names="period")
    monthly["year_month"] = monthly["period"].astype(str)
    monthly["expected_minute_rows"] = monthly["period"].dt.days_in_month * 1440
    monthly["raw_timestamp_coverage_pct"] = (
        100.0 * monthly["raw_rows"] / monthly["expected_minute_rows"]
    )
    monthly["core_sensor_availability_pct"] = np.where(
        monthly["raw_rows"] > 0,
        100.0 * monthly["core_valid_rows"] / monthly["raw_rows"],
        0.0,
    )
    monthly["retained_pct_of_raw"] = 100.0 * monthly["valid_operational_rows"] / monthly["raw_rows"]
    monthly["retained_pct_of_raw"] = monthly["retained_pct_of_raw"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    monthly["eligible_primary_month"] = (
        (monthly["raw_timestamp_coverage_pct"] >= MIN_RAW_MONTH_COVERAGE_PCT)
        & (monthly["core_sensor_availability_pct"] >= MIN_CORE_SENSOR_AVAILABILITY_PCT)
    )
    monthly["exclusion_reason"] = np.select(
        [
            monthly["raw_timestamp_coverage_pct"] < MIN_RAW_MONTH_COVERAGE_PCT,
            monthly["core_sensor_availability_pct"] < MIN_CORE_SENSOR_AVAILABILITY_PCT,
        ],
        [
            "insufficient timestamp coverage",
            "insufficient core-sensor availability",
        ],
        default="eligible",
    )
    monthly = monthly.drop(columns=["period"])
    monthly.insert(0, "site", site)

    return harmonized, flow, monthly, pd.DataFrame(invalid_counts)


class DetectorBundle:
    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.isolation_forest = IsolationForest(
            n_estimators=200,
            max_samples="auto",
            contamination="auto",
            random_state=SEED,
            n_jobs=-1,
        )
        self.autoencoder: KerasDenseAutoencoder | None = None
        self.if_threshold: float | None = None
        self.ae_threshold: float | None = None

    def fit(self, data: pd.DataFrame) -> "DetectorBundle":
        values = data[FEATURES].to_numpy(dtype=np.float64)
        scaled = self.scaler.fit_transform(values)
        self.isolation_forest.fit(scaled)
        self.autoencoder = KerasDenseAutoencoder(input_dim=scaled.shape[1], seed=SEED)
        self.autoencoder.fit(scaled)
        if_score = -self.isolation_forest.score_samples(scaled)
        reconstruction = self.autoencoder.predict(scaled)
        ae_score = np.mean((scaled - reconstruction) ** 2, axis=1)
        self.if_threshold = float(np.quantile(if_score, 0.99))
        self.ae_threshold = float(np.quantile(ae_score, 0.99))
        return self

    def score(
        self,
        data: pd.DataFrame,
        scaler: StandardScaler | None = None,
        if_threshold: float | None = None,
        ae_threshold: float | None = None,
    ) -> pd.DataFrame:
        if self.autoencoder is None or self.if_threshold is None or self.ae_threshold is None:
            raise RuntimeError("DetectorBundle must be fitted before scoring.")
        active_scaler = scaler or self.scaler
        values = data[FEATURES].to_numpy(dtype=np.float64)
        scaled = active_scaler.transform(values)
        if_score = -self.isolation_forest.score_samples(scaled)
        reconstruction = self.autoencoder.predict(scaled)
        ae_score = np.mean((scaled - reconstruction) ** 2, axis=1)
        if_cut = self.if_threshold if if_threshold is None else if_threshold
        ae_cut = self.ae_threshold if ae_threshold is None else ae_threshold
        if_flag = if_score > float(if_cut)
        ae_flag = ae_score > float(ae_cut)
        return pd.DataFrame(
            {
                "if_score": if_score,
                "ae_score": ae_score,
                "if_anomaly": if_flag.astype(int),
                "ae_anomaly": ae_flag.astype(int),
                "intersection_anomaly": (if_flag & ae_flag).astype(int),
                "union_anomaly": (if_flag | ae_flag).astype(int),
            },
            index=data.index,
        )


def summarize_rates(data: pd.DataFrame, score_columns: list[str], setting: str) -> pd.DataFrame:
    summary = data.groupby(["site", "year_month", "season"], as_index=False).agg(
        observations=("datetime", "size"),
        **{f"{column}_count": (column, "sum") for column in score_columns},
    )
    for column in score_columns:
        summary[f"{column}_rate_pct"] = 100.0 * summary[f"{column}_count"] / summary["observations"]
    summary.insert(1, "setting", setting)
    return summary


def build_figures(coverage: pd.DataFrame, rates: pd.DataFrame) -> None:
    figure_dir = OUTPUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)
    for axis, site in zip(axes, ["Orlando", "Windsor"]):
        subset = coverage.loc[coverage["site"] == site].copy()
        subset["month_date"] = pd.to_datetime(subset["year_month"] + "-01")
        eligible = subset["eligible_primary_month"]
        axis.plot(
            subset["month_date"],
            subset["raw_timestamp_coverage_pct"],
            marker="o",
            color="#2b6f88",
            label="Raw timestamp coverage",
        )
        axis.plot(
            subset["month_date"],
            subset["core_sensor_availability_pct"],
            marker="s",
            color="#d17a22",
            label="Core-sensor availability",
        )
        axis.scatter(
            subset.loc[~eligible, "month_date"],
            subset.loc[~eligible, "raw_timestamp_coverage_pct"],
            marker="x",
            s=65,
            color="#b22222",
            label="Excluded month",
            zorder=5,
        )
        axis.axhline(MIN_RAW_MONTH_COVERAGE_PCT, color="#2b6f88", linestyle="--", alpha=0.55)
        axis.axhline(MIN_CORE_SENSOR_AVAILABILITY_PCT, color="#d17a22", linestyle=":", alpha=0.7)
        axis.set_title(f"{site}: monthly completeness and sensor availability")
        axis.set_ylabel("Coverage (%)")
        axis.tick_params(axis="x", rotation=90)
        axis.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        axis.set_ylim(-2, 105)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(loc="lower left", ncol=3)
    fig.tight_layout()
    fig.savefig(figure_dir / "monthly_data_quality_coverage.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    selected = rates.loc[
        rates["setting"].isin(
            ["Orlando model", "Orlando zero-shot", "Windsor calibrated", "Windsor site-specific"]
        )
    ].copy()
    selected["month_date"] = pd.to_datetime(selected["year_month"] + "-01")
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for (site, setting), group in selected.groupby(["site", "setting"]):
        group = group.sort_values("month_date")
        axis = axes[0] if site == "Orlando" else axes[1]
        label = setting if site == "Windsor" else "Orlando model"
        axis.plot(group["month_date"], group["union_anomaly_rate_pct"], marker="o", label=label)
    axes[0].set_title("Orlando temporal evaluation: eligible complete months")
    axes[1].set_title("Windsor future evaluation: eligible complete months")
    for axis in axes:
        axis.set_ylabel("Union flagging rate (%)")
        axis.grid(alpha=0.25)
        axis.legend()
    axes[1].set_xlabel("Month")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[1].tick_params(axis="x", rotation=90)
    fig.tight_layout()
    fig.savefig(figure_dir / "monthly_union_flagging_rates_eligible_months.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_reproducibility()
    tf = require_tensorflow()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    clean = {}
    flow_rows = []
    coverage_rows = []
    invalid_rows = []
    for site, config in SITE_CONFIG.items():
        data, flow, monthly, invalid = clean_site(site, config)
        clean[site] = data
        flow_rows.append(flow)
        coverage_rows.append(monthly)
        invalid_rows.append(invalid)
        data.to_csv(OUTPUT / f"harmonized_{site.lower()}.csv.gz", index=False, compression="gzip")

    flow = pd.DataFrame(flow_rows)
    coverage = pd.concat(coverage_rows, ignore_index=True)
    invalid = pd.concat(invalid_rows, ignore_index=True)
    flow.to_csv(OUTPUT / "data_cleaning_flow.csv", index=False)
    coverage.to_csv(OUTPUT / "monthly_data_coverage.csv", index=False)
    invalid.to_csv(OUTPUT / "invalid_sensor_counts.csv", index=False)

    eligible_months = {
        site: set(
            coverage.loc[
                (coverage["site"] == site) & coverage["eligible_primary_month"],
                "year_month",
            ]
        )
        for site in ["Orlando", "Windsor"]
    }

    # Explicit source reference period; only eligible complete months enter training or evaluation.
    orlando_train = clean["Orlando"].loc[
        (clean["Orlando"]["year"] == 2022)
        & clean["Orlando"]["year_month"].isin(eligible_months["Orlando"])
    ].copy()
    orlando_later_all = clean["Orlando"].loc[clean["Orlando"]["year"] >= 2023].copy()
    orlando_later = orlando_later_all.loc[
        orlando_later_all["year_month"].isin(eligible_months["Orlando"])
    ].copy()
    windsor = clean["Windsor"].copy()
    # A full annual target reference cycle avoids calibrating only to one season.
    windsor_reference_all = windsor.loc[
        (windsor["datetime"] >= "2022-10-01") & (windsor["datetime"] < "2023-10-01")
    ].copy()
    windsor_reference = windsor_reference_all.loc[
        windsor_reference_all["year_month"].isin(eligible_months["Windsor"])
    ].copy()
    windsor_evaluation_all = windsor.loc[windsor["datetime"] >= "2023-10-01"].copy()
    windsor_evaluation = windsor_evaluation_all.loc[
        windsor_evaluation_all["year_month"].isin(eligible_months["Windsor"])
    ].copy()

    detector = DetectorBundle().fit(orlando_train)
    detector.autoencoder.save(OUTPUT / "orlando_dense_autoencoder.keras")
    threshold_table = pd.DataFrame(
        [
            {
                "training_site": "Orlando",
                "training_period": "2022",
                "training_observations": len(orlando_train),
                "if_score_99th_percentile": detector.if_threshold,
                "ae_mse_99th_percentile": detector.ae_threshold,
                "ae_iterations": detector.autoencoder.n_iter_,
                "ae_final_loss": detector.autoencoder.loss_,
                "ae_final_validation_loss": detector.autoencoder.val_loss_,
                "autoencoder_architecture": "5-4-2-4-5",
            }
        ]
    )
    threshold_table.to_csv(OUTPUT / "model_thresholds.csv", index=False)

    score_columns = ["if_anomaly", "ae_anomaly", "intersection_anomaly", "union_anomaly"]
    orlando_scored_all = pd.concat(
        [
            orlando_later_all.reset_index(drop=True),
            detector.score(orlando_later_all).reset_index(drop=True),
        ],
        axis=1,
    )
    orlando_scored = pd.concat([orlando_later.reset_index(drop=True), detector.score(orlando_later).reset_index(drop=True)], axis=1)
    windsor_zero_all = pd.concat(
        [
            windsor_evaluation_all.reset_index(drop=True),
            detector.score(windsor_evaluation_all).reset_index(drop=True),
        ],
        axis=1,
    )
    windsor_zero = pd.concat(
        [windsor_evaluation.reset_index(drop=True), detector.score(windsor_evaluation).reset_index(drop=True)],
        axis=1,
    )

    # Target calibration changes only scaling and score thresholds; model weights remain Orlando-trained.
    target_scaler = StandardScaler().fit(windsor_reference[FEATURES].to_numpy(dtype=np.float64))
    reference_uncalibrated_thresholds = detector.score(
        windsor_reference,
        scaler=target_scaler,
        if_threshold=float("inf"),
        ae_threshold=float("inf"),
    )
    target_if_threshold = float(np.quantile(reference_uncalibrated_thresholds["if_score"], 0.99))
    target_ae_threshold = float(np.quantile(reference_uncalibrated_thresholds["ae_score"], 0.99))
    windsor_cal_scores = detector.score(
        windsor_evaluation,
        scaler=target_scaler,
        if_threshold=target_if_threshold,
        ae_threshold=target_ae_threshold,
    )
    windsor_cal_scores_all = detector.score(
        windsor_evaluation_all,
        scaler=target_scaler,
        if_threshold=target_if_threshold,
        ae_threshold=target_ae_threshold,
    )
    windsor_cal_all = pd.concat(
        [
            windsor_evaluation_all.reset_index(drop=True),
            windsor_cal_scores_all.reset_index(drop=True),
        ],
        axis=1,
    )
    windsor_cal = pd.concat(
        [windsor_evaluation.reset_index(drop=True), windsor_cal_scores.reset_index(drop=True)], axis=1
    )

    # Independent external-site replication: same method, parameters learned from Windsor's
    # first annual cycle, evaluated only on later Windsor observations.
    windsor_detector = DetectorBundle().fit(windsor_reference)
    windsor_detector.autoencoder.save(OUTPUT / "windsor_dense_autoencoder.keras")
    windsor_specific = pd.concat(
        [
            windsor_evaluation.reset_index(drop=True),
            windsor_detector.score(windsor_evaluation).reset_index(drop=True),
        ],
        axis=1,
    )
    windsor_specific_all = pd.concat(
        [
            windsor_evaluation_all.reset_index(drop=True),
            windsor_detector.score(windsor_evaluation_all).reset_index(drop=True),
        ],
        axis=1,
    )
    threshold_table = pd.concat(
        [
            threshold_table,
            pd.DataFrame(
                [
                    {
                        "training_site": "Windsor",
                        "training_period": "2022-10-01 to 2023-09-30",
                        "training_observations": len(windsor_reference),
                        "if_score_99th_percentile": windsor_detector.if_threshold,
                        "ae_mse_99th_percentile": windsor_detector.ae_threshold,
                        "ae_iterations": windsor_detector.autoencoder.n_iter_,
                        "ae_final_loss": windsor_detector.autoencoder.loss_,
                        "ae_final_validation_loss": windsor_detector.autoencoder.val_loss_,
                        "autoencoder_architecture": "5-4-2-4-5",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    threshold_table.to_csv(OUTPUT / "model_thresholds.csv", index=False)

    calibration_table = pd.DataFrame(
        [
            {
                "target_site": "Windsor",
                "reference_period": "2022-10-01 to 2023-09-30",
                "reference_observations": len(windsor_reference),
                "if_score_99th_percentile": target_if_threshold,
                "ae_mse_99th_percentile": target_ae_threshold,
                "model_weights_retrained": False,
            }
        ]
    )
    calibration_table.to_csv(OUTPUT / "windsor_calibration_thresholds.csv", index=False)

    rates = pd.concat(
        [
            summarize_rates(orlando_scored, score_columns, "Orlando model"),
            summarize_rates(windsor_zero, score_columns, "Orlando zero-shot"),
            summarize_rates(windsor_cal, score_columns, "Windsor calibrated"),
            summarize_rates(windsor_specific, score_columns, "Windsor site-specific"),
        ],
        ignore_index=True,
    )
    rates.to_csv(OUTPUT / "monthly_detector_rates.csv", index=False)

    all_available_rates = pd.concat(
        [
            summarize_rates(orlando_scored_all, score_columns, "Orlando model"),
            summarize_rates(windsor_zero_all, score_columns, "Orlando zero-shot"),
            summarize_rates(windsor_cal_all, score_columns, "Windsor calibrated"),
            summarize_rates(windsor_specific_all, score_columns, "Windsor site-specific"),
        ],
        ignore_index=True,
    )
    all_available_rates.to_csv(OUTPUT / "monthly_detector_rates_all_available.csv", index=False)

    aggregate_rates = (
        rates.groupby(["site", "setting"], as_index=False)
        .agg(
            observations=("observations", "sum"),
            if_anomaly_count=("if_anomaly_count", "sum"),
            ae_anomaly_count=("ae_anomaly_count", "sum"),
            intersection_anomaly_count=("intersection_anomaly_count", "sum"),
            union_anomaly_count=("union_anomaly_count", "sum"),
        )
    )
    for column in score_columns:
        aggregate_rates[f"{column}_rate_pct"] = 100.0 * aggregate_rates[f"{column}_count"] / aggregate_rates["observations"]
    aggregate_rates.to_csv(OUTPUT / "aggregate_detector_rates.csv", index=False)

    # Compare only identical eligible future calendar months at both sites.
    matched_months = sorted(
        set(orlando_scored["year_month"]).intersection(set(windsor_zero["year_month"]))
    )
    matched_inputs = {
        "Orlando model": orlando_scored.loc[orlando_scored["year_month"].isin(matched_months)],
        "Orlando zero-shot": windsor_zero.loc[windsor_zero["year_month"].isin(matched_months)],
        "Windsor calibrated": windsor_cal.loc[windsor_cal["year_month"].isin(matched_months)],
        "Windsor site-specific": windsor_specific.loc[
            windsor_specific["year_month"].isin(matched_months)
        ],
    }
    matched_rows = []
    for setting, data in matched_inputs.items():
        site = str(data["site"].iloc[0])
        row = {
            "site": site,
            "setting": setting,
            "matched_months": ",".join(matched_months),
            "observations": len(data),
        }
        for column in score_columns:
            count = int(data[column].sum())
            row[f"{column}_count"] = count
            row[f"{column}_rate_pct"] = 100.0 * count / len(data)
        matched_rows.append(row)
    matched_rates = pd.DataFrame(matched_rows)
    matched_rates.to_csv(OUTPUT / "matched_month_detector_rates.csv", index=False)

    # Sensitivity of results to reasonable month-completeness criteria.
    coverage_lookup = coverage.set_index(["site", "year_month"])
    sensitivity_rows = []
    all_scored = {
        "Orlando model": orlando_scored_all,
        "Orlando zero-shot": windsor_zero_all,
        "Windsor calibrated": windsor_cal_all,
        "Windsor site-specific": windsor_specific_all,
    }
    for raw_cut in [85.0, 90.0, 95.0]:
        for core_cut in [75.0, 80.0, 85.0]:
            for setting, data in all_scored.items():
                site = str(data["site"].iloc[0])
                site_coverage = coverage.loc[coverage["site"] == site]
                accepted = set(
                    site_coverage.loc[
                        (site_coverage["raw_timestamp_coverage_pct"] >= raw_cut)
                        & (site_coverage["core_sensor_availability_pct"] >= core_cut),
                        "year_month",
                    ]
                )
                subset = data.loc[data["year_month"].isin(accepted)]
                sensitivity_rows.append(
                    {
                        "minimum_raw_coverage_pct": raw_cut,
                        "minimum_core_sensor_availability_pct": core_cut,
                        "site": site,
                        "setting": setting,
                        "eligible_month_count": subset["year_month"].nunique(),
                        "observations": len(subset),
                        "union_anomaly_count": int(subset["union_anomaly"].sum()),
                        "union_anomaly_rate_pct": (
                            100.0 * subset["union_anomaly"].sum() / len(subset)
                            if len(subset)
                            else np.nan
                        ),
                    }
                )
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(OUTPUT / "month_eligibility_sensitivity.csv", index=False)

    seasonal_rates = (
        rates.groupby(["site", "setting", "season"], as_index=False)
        .agg(
            observations=("observations", "sum"),
            if_anomaly_count=("if_anomaly_count", "sum"),
            ae_anomaly_count=("ae_anomaly_count", "sum"),
            intersection_anomaly_count=("intersection_anomaly_count", "sum"),
            union_anomaly_count=("union_anomaly_count", "sum"),
        )
    )
    for column in score_columns:
        seasonal_rates[f"{column}_rate_pct"] = 100.0 * seasonal_rates[f"{column}_count"] / seasonal_rates["observations"]
    seasonal_rates.to_csv(OUTPUT / "seasonal_detector_rates.csv", index=False)

    # Marginal feature-shift diagnostics; these do not imply fault-classification accuracy.
    shift_rows = []
    source_sample = orlando_train.sample(min(100_000, len(orlando_train)), random_state=SEED)
    target_sample = windsor.sample(min(100_000, len(windsor)), random_state=SEED)
    for feature in FEATURES:
        shift_rows.append(
            {
                "feature": feature,
                "orlando_2022_median": float(source_sample[feature].median()),
                "windsor_median": float(target_sample[feature].median()),
                "wasserstein_distance_original_units": float(
                    wasserstein_distance(source_sample[feature], target_sample[feature])
                ),
            }
        )
    pd.DataFrame(shift_rows).to_csv(OUTPUT / "cross_site_feature_shift.csv", index=False)

    build_figures(coverage, rates)

    run_summary = {
        "seed": SEED,
        "tensorflow_version": tf.__version__,
        "daylight_poa_threshold_wm2": DAYLIGHT_POA,
        "minimum_valid_panel_sensors": MIN_VALID_PANEL_SENSORS,
        "features": FEATURES,
        "autoencoder": {
            "framework": "TensorFlow/Keras",
            "architecture": [len(FEATURES), *AUTOENCODER_HIDDEN_UNITS, len(FEATURES)],
            "latent_dimension": AUTOENCODER_LATENT_DIM,
            "hidden_activation": "relu",
            "output_activation": "linear",
            "loss": "mean_squared_error",
            "optimizer": "Adam",
            "learning_rate": AUTOENCODER_LEARNING_RATE,
            "batch_size": AUTOENCODER_BATCH_SIZE,
            "maximum_epochs": AUTOENCODER_MAX_EPOCHS,
            "early_stopping_patience": AUTOENCODER_PATIENCE,
            "reference_only_validation_fraction": AUTOENCODER_VALIDATION_FRACTION,
        },
        "orlando_training_observations_2022": len(orlando_train),
        "orlando_later_observations": len(orlando_later),
        "windsor_observations": len(windsor),
        "windsor_reference_observations": len(windsor_reference),
        "windsor_future_evaluation_observations": len(windsor_evaluation),
        "minimum_raw_month_coverage_pct": MIN_RAW_MONTH_COVERAGE_PCT,
        "minimum_core_sensor_availability_pct": MIN_CORE_SENSOR_AVAILABILITY_PCT,
        "matched_future_months": matched_months,
        "limitations": [
            "No independently verified fault labels are available.",
            "Cross-site results measure statistical/operational transfer, not diagnostic accuracy.",
            "The source reference period is not assumed to be fault-free.",
            "Hydro-thermal threshold sensitivity is evaluated separately.",
        ],
    }
    (OUTPUT / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    print("\nDATA CLEANING FLOW")
    print(flow.to_string(index=False))
    print("\nMODEL THRESHOLDS")
    print(threshold_table.to_string(index=False))
    print("\nAGGREGATE DETECTOR RATES")
    print(aggregate_rates.round(4).to_string(index=False))
    print("\nMATCHED-MONTH DETECTOR RATES")
    print(matched_rates.round(4).to_string(index=False))
    print(f"\nOutputs written to: {OUTPUT}")


if __name__ == "__main__":
    main()
