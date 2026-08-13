# FPV physics-guarded anomaly reporting: reproducibility archive

## Scope

This archive supports the revised manuscript's temporal and cross-site anomaly-screening analysis, reference and threshold sensitivity checks, detector ablation, operating-regime robustness, component-specific interpretability, secondary unsupervised baselines, and frozen multi-model structured-reporting experiment.

The public datasets do not provide independently verified normal/fault labels. Accordingly, the archived percentages are anomaly-flagging proportions and structured-reporting consistency measures—not sensitivity, specificity, false-positive rates, fault prevalence, causal validation, autonomous maintenance performance or diagnostic accuracy.

## Archive map

| Directory | Contents |
|---|---|
| `analysis/` | Canonical Python implementations of the detector, reference sensitivity, ablation, guardrail, clustering, interpretability and secondary-baseline analyses |
| `data/` | Raw-data placement instructions and official dataset links; raw OEDI archives are not redistributed |
| `results/detector_and_transfer/` | Corrected finalized Orlando/Windsor data-quality, trained autoencoders, temporal-transfer, cross-site and monthly-rate outputs |
| `results/reference_sensitivity/` | Reference construction, chronology and size-matched seasonal-control outputs |
| `results/detector_branch_threshold/` | Branch ablation, threshold sensitivity, detector agreement and prompt-routing outputs |
| `results/guardrail_sensitivity/` | Hydro-thermal guardrail and physics-nominal-proxy sensitivity outputs |
| `results/cluster_robustness/` | Threshold, initialization and alternative-clustering robustness outputs |
| `results/interpretability/` | Isolation Forest SHAP, autoencoder reconstruction and regime-provenance explanations |
| `results/secondary_baselines/` | Size-matched IF, autoencoder, One-Class SVM and Local Outlier Factor comparison |
| `results/llm_confirmatory/` | All 540 LLM generations, nine deterministic reports, environment metadata, schema validation and PCR audits |
| `llm_protocol/` | Frozen cases, raw/guarded prompts, output schema, configuration, confirmatory notebook and audit scripts |
| `manuscript_evidence/convenience_table_exports/` | Convenience CSV copies of manuscript Tables 1–9; these are not independent derivations or verification evidence |
| `manuscript_evidence/figures/` | Figures 1–4 as cited in the revised manuscript |
| `MANIFEST_SHA256.txt` | SHA-256 checksums for every archived file |
| `MANUSCRIPT_RESULT_RECONCILIATION.json` | Automated checks linking the corrected outputs to the manuscript's headline results |

## Raw data

Download the official OEDI archives from <https://data.openei.org/submissions/6179> and place the two ZIP files in `data/` using the filenames shown in `data/PLACE_RAW_DATA_HERE.txt`. The analysis reads the ZIP archives directly. Do not manually alter the source CSV files.

Dataset citation: Matam, M., Hernandez, R. R., Sekulic, B., Cagle, A. E., Jordan, D., Chasar, D., and Kettles, C. *High-Resolution Floating Solar PV Data from Multiple Sites*. Open Energy Data Initiative. DOI: <https://doi.org/10.25984/2441306>.

## Detector-analysis environment

Recommended: Python 3.12, 16 GB RAM and at least 10 GB free disk space. Native Windows execution is CPU-only for TensorFlow 2.11 and later; GPU execution is not required for the five-feature dense autoencoder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy or link the two official raw ZIP files from `data/` into `upload/`, then run from the archive root:

```powershell
python analysis/fpv_revision_pipeline.py
python analysis/reference_period_sensitivity.py
python analysis/size_matched_reference_control.py
python analysis/detector_branch_threshold_analysis.py
python analysis/guardrail_sensitivity.py
python analysis/cluster_robustness.py
python analysis/end_to_end_interpretability.py
python analysis/secondary_baseline_comparison.py
```

The first command creates the harmonized intermediate datasets required by the later analyses. Fixed random seed: 42. The scripts retain their documented dependency order.

## Frozen LLM experiment

The confirmatory experiment comprised 3 models × 9 cases × 2 prompt conditions × 10 repetitions = 540 generations, plus nine deterministic comparator reports. The exact prompts, cases, JSON schema, configuration and notebook are in `llm_protocol/`. Complete model outputs and audits are in `results/llm_confirmatory/`.

Recorded models and immutable revisions:

- `mistralai/Mistral-7B-Instruct-v0.3` — `c170c708c41dac9275d15a8fff4eca08d52bab71`
- `meta-llama/Meta-Llama-3-8B-Instruct` — `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`
- `Qwen/Qwen2-7B-Instruct` — `f2826a00ceef68f0f2b946d945ecc0477ce4450c`

Generation used NF4 four-bit quantization, temperature 0.7, top-p 0.9, a maximum of 384 new tokens and ten frozen repetitions per model–case–condition. Exact runtime package versions and GPU metadata are retained in each model's environment JSON. No Hugging Face token is included.

To recompute the final validation summaries from the frozen outputs, run the two audit programs from `llm_protocol/` after preserving the directory layout expected by the notebook. The existing audit CSVs are the authoritative frozen results used in the manuscript.

## Manuscript evidence

Tables 1–9 in `manuscript_evidence/convenience_table_exports/` were copied directly from the final clean manuscript solely for convenient access. They are not independent derivations and do not constitute verification. The authoritative machine-generated evidence is retained under `results/`, and its reconciliation with the manuscript is documented in `MANUSCRIPT_RESULT_RECONCILIATION.json`. Figure filenames match the revised article numbering. The full row-level LLM audit remains in this archive because it is unsuitable for placement in the article body.

Table 5 runtime note: runtime is hardware- and execution-dependent. The representative runtimes reproduced in the manuscript table were not generated in the same execution as the archived rerun used for the flag counts. The archived rerun timings are recorded in `results/secondary_baselines/runtime_seconds.csv`; this timing difference does not affect counts, rates, agreement statistics or conclusions.

## Integrity and privacy

`MANIFEST_SHA256.txt` records every file checksum. The corrected detector outputs were regenerated as one dependency-ordered run on 2026-08-13. `MANUSCRIPT_RESULT_RECONCILIATION.json` records 36 manuscript-facing checks. Runtime values are hardware- and run-dependent; the archived rerun timings may differ from the representative timings reported in the article while counts, rates, agreement measures and temporal-variability statistics remain reproducible. This package excludes raw sensor archives, harmonized large intermediates, virtual environments, caches, LLM model weights, API/Hugging Face tokens, author documents, reviewer correspondence, personal directories and obsolete pilot outputs.

## Reuse note

The archive is provided to reproduce and inspect the reported research workflow. Before depositing it in a public repository, the authors should attach the software license required by the chosen repository or journal. Third-party datasets and model weights remain governed by their original licenses and access terms.
