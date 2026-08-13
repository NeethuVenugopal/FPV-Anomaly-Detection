"""Apply the frozen pilot PCR-v2 rubric to the independent confirmatory run."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

import comment9_automated_pcr_audit_v2 as rubric


PROTOCOL_VERSION = "comment9-confirmatory-v1-pcr-v2"
DEFAULT_ROOT = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("FPV_BENCHMARK_ROOT", str(DEFAULT_ROOT)))
RESULTS_DIR = ROOT / "confirmatory_results"
CASES_FILE = ROOT / "data" / "representative_llm_cases.csv"
EXPECTED_LLM_COUNTS = {"mistral": 180, "llama3": 180, "qwen2": 180}
EXPECTED_BASELINE_COUNT = 9
EXPECTED_TOTAL = 549


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return records


def load_results() -> tuple[pd.DataFrame, list[Path]]:
    paths = sorted(RESULTS_DIR.glob("*/confirmatory_generations.jsonl"))
    baseline = RESULTS_DIR / "confirmatory_deterministic_baseline.jsonl"
    if baseline.exists():
        paths.append(baseline)
    if not paths:
        raise FileNotFoundError(f"No confirmatory checkpoints beneath {RESULTS_DIR}")
    records: list[dict[str, Any]] = []
    for path in paths:
        records.extend(load_jsonl(path))
    frame = pd.DataFrame(records)
    required = {"output_id", "model_key", "condition", "case_id", "cluster", "schema_valid", "parsed_json"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError("Confirmatory results are missing: " + ", ".join(missing))
    if frame["output_id"].duplicated().any():
        raise ValueError("Duplicate confirmatory output IDs detected")
    frame["schema_valid"] = frame["schema_valid"].fillna(False).astype(bool)
    return frame, paths


def validate_counts(frame: pd.DataFrame) -> None:
    counts = frame.groupby("model_key").size().astype(int).to_dict()
    expected = {**EXPECTED_LLM_COUNTS, "deterministic": EXPECTED_BASELINE_COUNT}
    problems = {key: {"expected": number, "observed": counts.get(key, 0)}
                for key, number in expected.items() if counts.get(key, 0) != number}
    if problems or len(frame) != EXPECTED_TOTAL:
        raise ValueError(
            "Do not calculate confirmatory PCR on an incomplete run. "
            + json.dumps({"groups": problems, "expected_total": EXPECTED_TOTAL, "observed_total": len(frame)})
        )
    protocols = set(frame.loc[frame.model_key != "deterministic", "protocol_version"].dropna())
    if protocols != {"comment9-confirmatory-v1"}:
        raise ValueError(f"Unexpected protocol versions: {sorted(protocols)}")


def main() -> None:
    if not CASES_FILE.exists():
        raise FileNotFoundError(f"Missing frozen cases: {CASES_FILE}")
    results, checkpoint_paths = load_results()
    validate_counts(results)
    cases = pd.read_csv(CASES_FILE)
    if len(cases) != 9:
        raise ValueError(f"Expected 9 frozen cases; found {len(cases)}")
    context = [
        "case_id", "cluster", "poa_wm2", "panel_temp_c", "water_temp_c",
        "delta_panel_water_c", "ambient_temp_c", "rh_pct", "triggered_predicate",
        "guardrail_category", "prompt_routing", "permitted_claim",
    ]
    audit = results.merge(cases[context], on=["case_id", "cluster"], how="left", validate="many_to_one")
    if audit["poa_wm2"].isna().any():
        raise ValueError("A confirmatory output did not match a frozen case")
    scored = pd.DataFrame([rubric.score_output(row) for _, row in audit.iterrows()])
    audit = pd.concat([audit.reset_index(drop=True), scored], axis=1)
    rates = rubric.summarize_rates(audit)
    rules = rubric.summarize_rules(audit)
    repeats = rubric.summarize_repetitions(audit)

    prefix = "confirmatory_deterministic_pcr_v2"
    audit_file = RESULTS_DIR / f"{prefix}_observation_audit.csv"
    summary_file = RESULTS_DIR / f"{prefix}_summary.csv"
    rule_file = RESULTS_DIR / f"{prefix}_rule_summary.csv"
    repeat_file = RESULTS_DIR / f"{prefix}_repeated_run_variability.csv"
    example_file = RESULTS_DIR / f"{prefix}_pass_fail_examples.csv"
    metadata_file = RESULTS_DIR / f"{prefix}_metadata.json"
    audit.to_csv(audit_file, index=False)
    rates.to_csv(summary_file, index=False)
    rules.to_csv(rule_file, index=False)
    repeats.to_csv(repeat_file, index=False)
    examples = pd.concat([
        audit.loc[audit.end_to_end_pcr_pass].head(9),
        audit.loc[~audit.end_to_end_pcr_pass].head(18),
    ], ignore_index=True)
    example_columns = [
        "output_id", "model_key", "condition", "case_id", "cluster", "schema_valid",
        *[x for c in rubric.CRITERIA for x in (f"{c}_pass", f"{c}_triggers")],
        "all_pcr_rules_pass", "end_to_end_pcr_pass", "raw_response",
    ]
    examples[example_columns].to_csv(example_file, index=False)
    metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "rubric_protocol_version": rubric.PROTOCOL_VERSION,
        "rubric_sha256": sha256(Path(rubric.__file__)),
        "interpretation": "Frozen deterministic operational-consistency audit; not diagnostic accuracy or causal validation.",
        "design": "9 frozen cases x 10 new repetitions x 2 conditions x 3 LLMs = 540 LLM outputs; plus 9 deterministic outputs.",
        "denominators": {
            "conditional_pcr": "schema-valid outputs in the stated group",
            "end_to_end_pcr": "all requested outputs; schema-invalid outputs fail",
        },
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in [CASES_FILE, *checkpoint_paths]},
        "expected_counts": {**EXPECTED_LLM_COUNTS, "deterministic": EXPECTED_BASELINE_COUNT, "total": EXPECTED_TOTAL},
    }
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("CONFIRMATORY DETERMINISTIC PCR V2 — OVERALL")
    print(rates.loc[rates.scope == "overall"].round(2).to_string(index=False))
    print("\nCONFIRMATORY RULE-LEVEL CONDITIONAL PASS RATES")
    print(rules.round(2).to_string(index=False))
    print("\nCONFIRMATORY REPEATED-RUN VARIABILITY")
    print(repeats.round(2).to_string(index=False))
    print("\nObservation audit:", audit_file)
    print("Metadata:", metadata_file)


if __name__ == "__main__":
    main()
