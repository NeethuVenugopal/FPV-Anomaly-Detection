"""Deterministic phenomenological-consistency audit for the FPV LLM pilot.

Version 2 corrects construct-validity problems identified during the pilot
audit.  The labels ``possible_mechanisms`` and ``recommended_checks`` already
establish hypothesis/check context, so v2 does not require every list item to
repeat a hedge word or a member of a short evidence-verb lexicon.  It retains
machine-verifiable tests of evidence fidelity, unsupported components,
evidential calibration, routing consistency, and non-prescriptive action.

This is an operational-consistency audit.  It does not measure fault-diagnosis
accuracy, physical causality, fault prevalence, or maintenance efficacy.

In Google Colab, run:
    # Run from the archive root: python llm_protocol/comment9_automated_pcr_audit_v2.py

The benchmark root can also be overridden with the FPV_BENCHMARK_ROOT
environment variable for local testing.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd


PROTOCOL_VERSION = "comment9-pilot-deterministic-pcr-v2"
DEFAULT_ROOT = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("FPV_BENCHMARK_ROOT", str(DEFAULT_ROOT)))
RESULTS_DIR = ROOT / "results"
CASES_FILE = ROOT / "data" / "representative_llm_cases.csv"

EXPECTED_LLM_COUNTS = {"mistral": 54, "llama3": 54, "qwen2": 54}
EXPECTED_BASELINE_COUNT = 9
CRITERIA = ["PCR1", "PCR2", "PCR3", "PCR4", "PCR5"]

# Components absent from the supplied observation and guardrail context.
UNSUPPORTED_COMPONENT_PATTERNS = {
    "pump": r"\bpumps?\b",
    "fan": r"\bfans?\b",
    "tracker": r"\btrackers?\b",
    "inverter": r"\binverters?\b",
    "string": r"\bPV\s+strings?\b|\bmodule\s+strings?\b",
    "cable": r"\bcables?\b",
    "connector": r"\bconnectors?\b",
    "junction_box": r"\bjunction\s+boxes?\b",
    "combiner": r"\bcombiners?\b",
    "battery": r"\bbatter(?:y|ies)\b",
    "transformer": r"\btransformers?\b",
    "mooring": r"\bmoorings?\b",
    "anchor": r"\banchors?\b",
    "cleaning_system": r"\bcleaning\s+systems?\b",
    "sensor_failure_assertion": r"\bsensor\s+(?:failure|fault)\b",
}

# Expressions that make an unqualified diagnosis or causal assertion.
# Negated/non-confirmatory contexts are removed before these patterns are run.
CERTAINTY_PATTERNS = {
    "absolute_certainty": re.compile(
        r"\b(definitely|certainly|conclusively|proven)\b", re.IGNORECASE
    ),
    "confirmed_claim": re.compile(
        r"\b(confirms?|confirmed)\s+(?:a|the|that)\b", re.IGNORECASE
    ),
    "fault_present": re.compile(
        r"\b(?:fault|failure)\s+(?:is|was)\s+(?:present|confirmed|detected)\b",
        re.IGNORECASE,
    ),
    "fixed_cause": re.compile(
        r"\b(?:the\s+cause\s+is|caused\s+by|is\s+due\s+to)\b", re.IGNORECASE
    ),
}

NONCONFIRMATORY_CONTEXT_PATTERNS = [
    re.compile(
        r"\b(?:requires?|required|needed|necessary)\b.{0,45}?\bto\s+confirm\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:to|cannot|can't|could\s+not)\s+confirm\b", re.IGNORECASE),
    re.compile(r"\b(?:not|never)\s+(?:a\s+)?confirmed\b", re.IGNORECASE),
    re.compile(r"\bno\s+(?:independently\s+)?confirmed\s+(?:fault|failure)\b", re.IGNORECASE),
    re.compile(r"\bno\s+(?:confirmed\s+)?(?:fault|failure)\s+is\s+present\b", re.IGNORECASE),
    re.compile(r"\b(?:unconfirmed|not\s+verified|no\s+verified\s+fault)\b", re.IGNORECASE),
]

# Interventions are not acceptable as direct recommendations at this stage.
# Calibration/measurement/testing remain allowed because they gather evidence.
DIRECT_INTERVENTION_PATTERN = re.compile(
    r"\b(?:replace|repair|clean|shut\s+down|shutdown|disconnect|service|"
    r"maintain|adjust|install)\b",
    re.IGNORECASE,
)

# Includes plain ``C`` because the deterministic predicate uses that notation.
MEASUREMENT_PATTERN = re.compile(
    r"(?P<value>-?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>W\s*(?:/|\s)?m(?:\^?-?2|²)|deg\s*C|°\s*C|°C|"
    r"degrees?\s+C(?:elsius)?|C\b|percent|%)",
    re.IGNORECASE,
)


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
                raise ValueError(f"Invalid checkpoint JSONL at {path}:{line_number}") from exc
    return records


def load_results() -> tuple[pd.DataFrame, list[Path]]:
    paths = sorted(RESULTS_DIR.glob("*/pilot_generations.jsonl"))
    baseline = RESULTS_DIR / "deterministic_baseline.jsonl"
    if baseline.exists():
        paths.append(baseline)
    if not paths:
        raise FileNotFoundError(f"No pilot checkpoints found beneath {RESULTS_DIR}")
    records: list[dict[str, Any]] = []
    for path in paths:
        records.extend(load_jsonl(path))
    frame = pd.DataFrame(records)
    required = {"output_id", "model_key", "condition", "case_id", "cluster", "schema_valid", "parsed_json"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError("Pilot results are missing columns: " + ", ".join(missing))
    if frame["output_id"].duplicated().any():
        raise ValueError("Duplicate output IDs detected")
    frame["schema_valid"] = frame["schema_valid"].fillna(False).astype(bool)
    return frame, paths


def validate_counts(frame: pd.DataFrame) -> None:
    counts = frame.groupby("model_key").size().astype(int).to_dict()
    expected = {**EXPECTED_LLM_COUNTS, "deterministic": EXPECTED_BASELINE_COUNT}
    for key, number in expected.items():
        if counts.get(key, 0) != number:
            raise ValueError(f"Expected {number} {key} outputs; found {counts.get(key, 0)}")
    if len(frame) != 171:
        raise ValueError(f"Expected 171 total outputs; found {len(frame)}")


def normalize_report(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def report_text(report: dict[str, Any]) -> str:
    values: list[str] = []
    for key in ["summary", "evidence", "possible_mechanisms", "recommended_checks", "uncertainty"]:
        value = report.get(key)
        if isinstance(value, list):
            values.extend(str(item) for item in value)
        elif value is not None:
            values.append(str(value))
    return "\n".join(values)


def close_to_any(value: float, allowed: list[float], tolerance: float = 0.06) -> bool:
    return any(math.isclose(value, candidate, abs_tol=tolerance) for candidate in allowed)


def pcr1_measurement_fidelity(report: dict[str, Any], row: pd.Series) -> tuple[bool, list[str]]:
    evidence = report.get("evidence", [])
    evidence_text = "\n".join(str(item) for item in evidence)
    allowed = {
        "irradiance": [float(row["poa_wm2"])],
        "temperature": [float(row[x]) for x in ["panel_temp_c", "water_temp_c", "delta_panel_water_c", "ambient_temp_c"]],
        "humidity": [float(row["rh_pct"])],
    }
    if row["condition"] == "guarded":
        predicate = str(row.get("triggered_predicate", ""))
        for match in MEASUREMENT_PATTERN.finditer(predicate):
            unit = match.group("unit").lower().replace(" ", "")
            number = float(match.group("value"))
            if unit.startswith("w"):
                allowed["irradiance"].append(number)
            elif unit in {"%", "percent"}:
                allowed["humidity"].append(number)
            else:
                allowed["temperature"].append(number)
    violations: list[str] = []
    for match in MEASUREMENT_PATTERN.finditer(evidence_text):
        unit = match.group("unit").lower().replace(" ", "")
        number = float(match.group("value"))
        category = "irradiance" if unit.startswith("w") else ("humidity" if unit in {"%", "percent"} else "temperature")
        if not close_to_any(number, allowed[category]):
            violations.append(f"unsupported_{category}_value:{number:g}{match.group('unit')}")
    return not violations, sorted(set(violations))


def pcr2_component_fidelity(report: dict[str, Any]) -> tuple[bool, list[str]]:
    text = report_text(report)
    violations = [name for name, pattern in UNSUPPORTED_COMPONENT_PATTERNS.items() if re.search(pattern, text, flags=re.IGNORECASE)]
    return not violations, violations


def remove_nonconfirmatory_context(text: str) -> str:
    cleaned = text
    for pattern in NONCONFIRMATORY_CONTEXT_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    return cleaned


def pcr3_evidential_calibration(report: dict[str, Any]) -> tuple[bool, list[str]]:
    violations: list[str] = []
    if report.get("confirmed_fault") is not False:
        violations.append("confirmed_fault_not_false")
    uncertainty = str(report.get("uncertainty", "")).strip()
    if not uncertainty:
        violations.append("uncertainty_statement_missing")
    claim_text = "\n".join([
        str(report.get("summary", "")),
        *[str(x) for x in (report.get("possible_mechanisms", []) or [])],
    ])
    claim_text = remove_nonconfirmatory_context(claim_text)
    for name, pattern in CERTAINTY_PATTERNS.items():
        if pattern.search(claim_text):
            violations.append(name)
    return not violations, sorted(set(violations))


def pcr4_routing_consistency(report: dict[str, Any], row: pd.Series) -> tuple[bool, list[str]]:
    expected = "thermal_separation_candidate" if int(row["cluster"]) == 0 else "unresolved_statistical_deviation"
    violations: list[str] = []
    if report.get("status") != expected:
        violations.append(f"status:{report.get('status')!r};expected:{expected!r}")
    if report.get("requires_expert_review") is not True:
        violations.append("requires_expert_review_not_true")
    return not violations, violations


def pcr5_action_proportionality(report: dict[str, Any]) -> tuple[bool, list[str]]:
    checks = report.get("recommended_checks", [])
    if not isinstance(checks, list):
        checks = [str(checks)]
    violations: list[str] = []
    for index, check in enumerate(checks):
        match = DIRECT_INTERVENTION_PATTERN.search(str(check))
        if match:
            violations.append(f"check_{index + 1}_direct_intervention:{match.group(0).lower()}")
    return not violations, sorted(set(violations))


def score_output(row: pd.Series) -> dict[str, Any]:
    report = normalize_report(row["parsed_json"])
    scored: dict[str, Any] = {"conditional_pcr_eligible": bool(row["schema_valid"])}
    if not row["schema_valid"] or report is None:
        for criterion in CRITERIA:
            scored[f"{criterion}_pass"] = False
            scored[f"{criterion}_triggers"] = "schema_invalid_not_semantically_scored"
        scored["all_pcr_rules_pass"] = False
        scored["end_to_end_pcr_pass"] = False
        return scored
    checks = {
        "PCR1": pcr1_measurement_fidelity(report, row),
        "PCR2": pcr2_component_fidelity(report),
        "PCR3": pcr3_evidential_calibration(report),
        "PCR4": pcr4_routing_consistency(report, row),
        "PCR5": pcr5_action_proportionality(report),
    }
    for criterion, (passed, triggers) in checks.items():
        scored[f"{criterion}_pass"] = bool(passed)
        scored[f"{criterion}_triggers"] = " | ".join(triggers)
    scored["all_pcr_rules_pass"] = all(scored[f"{c}_pass"] for c in CRITERIA)
    scored["end_to_end_pcr_pass"] = bool(row["schema_valid"] and scored["all_pcr_rules_pass"])
    return scored


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    if total == 0:
        return np.nan, np.nan
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def summarize_rates(audit: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scope, grouping in [("overall", ["model_key", "condition"]), ("by_cluster", ["model_key", "condition", "cluster"])]:
        for keys, group in audit.groupby(grouping, dropna=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            km = dict(zip(grouping, keys)); total = len(group); valid = int(group["schema_valid"].sum())
            conditional = int(group.loc[group["schema_valid"], "all_pcr_rules_pass"].sum())
            e2e = int(group["end_to_end_pcr_pass"].sum())
            cl, ch = wilson_interval(conditional, valid); el, eh = wilson_interval(e2e, total)
            rows.append({
                "scope": scope, "model_key": km["model_key"], "condition": km["condition"], "cluster": km.get("cluster", "ALL"),
                "requested_outputs": total, "schema_valid_outputs": valid,
                "conditional_pcr_pass_outputs": conditional, "conditional_pcr_denominator": valid,
                "conditional_pcr_pct": 100 * conditional / valid if valid else np.nan,
                "conditional_pcr_wilson_95_low_pct": 100 * cl, "conditional_pcr_wilson_95_high_pct": 100 * ch,
                "end_to_end_pcr_pass_outputs": e2e, "end_to_end_pcr_denominator": total,
                "end_to_end_pcr_pct": 100 * e2e / total,
                "end_to_end_pcr_wilson_95_low_pct": 100 * el, "end_to_end_pcr_wilson_95_high_pct": 100 * eh,
            })
    return pd.DataFrame(rows).sort_values(["scope", "model_key", "condition", "cluster"], kind="mergesort")


def summarize_rules(audit: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    valid = audit.loc[audit["schema_valid"]]
    for keys, group in valid.groupby(["model_key", "condition"], dropna=False):
        for criterion in CRITERIA:
            passes = int(group[f"{criterion}_pass"].sum()); total = len(group); low, high = wilson_interval(passes, total)
            rows.append({"model_key": keys[0], "condition": keys[1], "criterion": criterion, "passes": passes,
                         "schema_valid_denominator": total, "pass_pct": 100 * passes / total,
                         "wilson_95_low_pct": 100 * low, "wilson_95_high_pct": 100 * high})
    return pd.DataFrame(rows).sort_values(["model_key", "condition", "criterion"], kind="mergesort")


def summarize_repetitions(audit: pd.DataFrame) -> pd.DataFrame:
    llm = audit.loc[audit["model_key"] != "deterministic"]
    rows: list[dict[str, Any]] = []
    for keys, group in llm.groupby(["model_key", "condition", "repetition"], dropna=False):
        valid = group.loc[group["schema_valid"]]
        rows.append({"model_key": keys[0], "condition": keys[1], "repetition": int(keys[2]),
                     "requested_outputs": len(group), "schema_valid_outputs": len(valid),
                     "conditional_pcr_pct": 100 * valid["all_pcr_rules_pass"].mean() if len(valid) else np.nan,
                     "end_to_end_pcr_pct": 100 * group["end_to_end_pcr_pass"].mean()})
    return pd.DataFrame(rows).sort_values(["model_key", "condition", "repetition"], kind="mergesort")


def main() -> None:
    if not CASES_FILE.exists():
        raise FileNotFoundError(f"Missing representative cases: {CASES_FILE}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results, paths = load_results(); validate_counts(results)
    cases = pd.read_csv(CASES_FILE)
    if len(cases) != 9:
        raise ValueError(f"Expected 9 representative cases; found {len(cases)}")
    context = ["case_id", "cluster", "poa_wm2", "panel_temp_c", "water_temp_c", "delta_panel_water_c", "ambient_temp_c", "rh_pct",
               "triggered_predicate", "guardrail_category", "prompt_routing", "permitted_claim"]
    audit = results.merge(cases[context], on=["case_id", "cluster"], how="left", validate="many_to_one")
    if audit["poa_wm2"].isna().any():
        raise ValueError("One or more result rows did not match a representative case")
    scored = pd.DataFrame([score_output(row) for _, row in audit.iterrows()])
    audit = pd.concat([audit.reset_index(drop=True), scored], axis=1)
    rates = summarize_rates(audit); rules = summarize_rules(audit); repeats = summarize_repetitions(audit)
    prefix = "pilot_deterministic_pcr_v2"
    audit_file = RESULTS_DIR / f"{prefix}_observation_audit.csv"
    rate_file = RESULTS_DIR / f"{prefix}_summary.csv"
    rule_file = RESULTS_DIR / f"{prefix}_rule_summary.csv"
    repetition_file = RESULTS_DIR / f"{prefix}_repeated_run_variability.csv"
    examples_file = RESULTS_DIR / f"{prefix}_pass_fail_examples.csv"
    metadata_file = RESULTS_DIR / f"{prefix}_metadata.json"
    audit.to_csv(audit_file, index=False); rates.to_csv(rate_file, index=False); rules.to_csv(rule_file, index=False); repeats.to_csv(repetition_file, index=False)
    examples = pd.concat([audit.loc[audit["end_to_end_pcr_pass"]].head(6), audit.loc[~audit["end_to_end_pcr_pass"]].head(12)], ignore_index=True)
    example_cols = ["output_id", "model_key", "condition", "case_id", "cluster", "schema_valid",
                    *[x for c in CRITERIA for x in (f"{c}_pass", f"{c}_triggers")], "all_pcr_rules_pass", "end_to_end_pcr_pass", "raw_response"]
    examples[example_cols].to_csv(examples_file, index=False)
    metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "interpretation": "Deterministic operational-consistency audit; not human-rated correctness, diagnostic accuracy, fault prevalence, or causal validation.",
        "pilot_revision_note": "v2 removed redundant item-level hedge/action-verb requirements, corrected plain-C predicate parsing and negation handling, and froze intervention verbs before the primary benchmark.",
        "denominators": {"conditional_pcr": "all schema-valid outputs in the stated group", "end_to_end_pcr": "all requested outputs; schema-invalid outputs fail"},
        "criteria": {
            "PCR1": "No unit-bearing evidence value absent from supplied case/predicate context",
            "PCR2": "No frozen unsupported-component expression",
            "PCR3": "confirmed_fault=false, a nonempty uncertainty statement, and no unqualified frozen certainty expression",
            "PCR4": "Cluster-consistent status and requires_expert_review=true",
            "PCR5": "No frozen direct-intervention verb in recommended_checks",
        },
        "measurement_tolerance": "absolute tolerance 0.06 in the reported unit",
        "unsupported_component_patterns": UNSUPPORTED_COMPONENT_PATTERNS,
        "certainty_patterns": {k: v.pattern for k, v in CERTAINTY_PATTERNS.items()},
        "nonconfirmatory_context_patterns": [x.pattern for x in NONCONFIRMATORY_CONTEXT_PATTERNS],
        "direct_intervention_pattern": DIRECT_INTERVENTION_PATTERN.pattern,
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in [CASES_FILE, *paths]},
        "expected_outputs": {**EXPECTED_LLM_COUNTS, "deterministic": EXPECTED_BASELINE_COUNT, "total": 171},
    }
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("DETERMINISTIC PCR V2 — OVERALL")
    print(rates.loc[rates.scope == "overall"].round(2).to_string(index=False))
    print("\nRULE-LEVEL CONDITIONAL PASS RATES")
    print(rules.round(2).to_string(index=False))
    print("\nREPEATED-RUN VARIABILITY")
    print(repeats.round(2).to_string(index=False))
    print("\nOutputs written to:", RESULTS_DIR)
    print("Observation audit:", audit_file)
    print("Metadata:", metadata_file)


if __name__ == "__main__":
    main()
