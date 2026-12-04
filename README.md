# Customer Churn and Retention

Which active telecom customers are most likely to leave, and how many false alarms come with identifying more churn cases? The UCI Iranian Churn dataset summarizes customer information from months 1–9 and records churn status at the end of month 12. [UCI dataset](https://doi.org/10.24432/C5JW3Z)

## Main findings

The two leading candidates are **XGBoost and TabPFN-2**, each using eight fields without tariff plan. The development comparison uses five grouped validation folds with 1,733 active records and 97 observed departures. The historical check uses 433 records and 24 departures from a previously examined split. Average precision (AP) summarizes how well the scores rank departures.

| Candidate | Development mean AP | Flags to catch 78 departures in development | Historical AP | Historical departures caught at the frozen cutoff |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.862 | 108 | 0.886 | 20 of 24 |
| TabPFN-2 | 0.967 | 79 | 0.981 | 16 of 24 |

TabPFN-2 ranked all 24 historical departures in its top 30 scores. XGBoost found 20 in its top 30 and caught more departures at its development-derived cutoff. At equal development capture, both models missed 13 departures without a recorded complaint. [Development comparison](docs/churn-workload.md#workload-at-a-common-recall-target) · [Paired errors and historical results](docs/churn-error-analysis.md)

The development experiments also compare logistic regression, Random Forest, and LightGBM on the same folds. Adding and removing fields one at a time measures what call duration, tariff plan, and age group contribute to each model. [Five-model comparison](docs/active-churn-model-comparison.md) · [Feature additions and removals](docs/active-churn-feature-additions.md)

## Project guide

- **Data preparation.** Source definitions, repeated records, the active cohort, and grouped splits. [Data audit](docs/data-audit.md) · [Data quality](docs/data-quality.md) · [Development and test split](docs/exploratory-analysis.md)
- **Feature selection.** Why the candidate sets expanded from four to six to nine fields and what changed in the errors. [Feature selection](docs/feature-selection.md) · [Churn without a recorded complaint](docs/no-complaint-analysis.md)
- **Model development.** Compare the complaint-and-usage rules, logistic regression, and nonlinear models. Inspect paired errors, the training-label control, and the historical results for the leading candidates. [Outreach baselines](docs/retention-baselines.md) · [Model comparison](docs/active-churn-model-comparison.md) · [Error and validation checks](docs/churn-error-analysis.md)
- **Retention decisions.** Check how recall and false alarms respond to threshold changes and review the proposed retention pilot. [Threshold sensitivity](docs/churn-threshold-sensitivity.md) · [Workload and scoring time](docs/churn-workload.md) · [Retention scenarios and pilot](docs/retention-scenarios.md)

## Reproduce

The project was verified with Python 3.14. The UCI Iranian Churn dataset is licensed under CC BY 4.0. Run the following commands from the repository root to download the data and reproduce the audit. [Dataset attribution](https://doi.org/10.24432/C5JW3Z)

```bash
mkdir -p data/raw
curl -fL 'https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip' -o data/raw/iranian-churn.zip
unzip -n data/raw/iranian-churn.zip 'Customer Churn.csv' -d data/raw
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python analysis/01_data_audit.py
.venv/bin/python analysis/check_data_quality.py
```

### Reproduce the main model results

Install the pinned model packages, download the published checkpoint, and run the candidate comparison from the repository root. The script verifies the checkpoint's SHA-256 before it scores the data. [Checkpoint provenance](docs/no-complaint-tabpfn.md#checkpoint-provenance)

```bash
.venv/bin/python -m pip install -r requirements-models.txt
tabpfn_checkpoint_dir=$(mktemp -d)
curl -fL 'https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/main/tabpfn-v2-classifier-v2_default.ckpt' \
  -o "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt"
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/analyze_churn_errors.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt"
```

The remaining reports list the commands for their experiments. On macOS, the tree libraries may require an OpenMP runtime on the library search path. [OpenMP setup](docs/no-complaint-boosting.md#reproduce) · [Threshold sensitivity](docs/churn-threshold-sensitivity.md#reproduce) · [Score reliability](docs/churn-score-calibration.md#reproduce)

## Limits

Recorded active status serves as a proxy for campaign eligibility and its exact measurement date is unclear. Model and feature choices were explored on data from one operator. The project uses raw outputs as risk scores for ranking. A later cohort with the same field and outcome definitions would allow validation of the frozen models and cutoffs, including recall and false alarms among customers without a complaint. A randomized retention pilot would estimate how many departures outreach prevents. [Scoring-window audit](docs/churn-error-analysis.md#confirm-the-scoring-window) · [Score reliability](docs/churn-score-calibration.md) · [Pilot design](docs/retention-scenarios.md#measure-the-effect-of-an-offer)

Built with PriorLabs-TabPFN. [Checkpoint license](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt)
