# Customer Churn and Retention

Which active telecom customers are most likely to leave, and how many false alarms come with identifying more churn cases? This project uses the UCI Iranian Churn dataset to compare logistic regression with rules based on complaints and usage. It evaluates the full risk ranking and explores how score thresholds trade off missed churn against false alarms. Fixed-size lists illustrate outreach scenarios.

## Original held-out result

| Method | Records selected | Churn cases captured | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Complaint and usage rule | 47 | 15 of 25 | 31.91% | 60% |
| Four-feature logistic regression | 47 | 17 of 25 | 36.17% | 68% |

The model captured two additional churn cases at the same capacity. Both lists captured 11 cases with a recorded complaint. Among records without a complaint, the model captured six cases and the rule captured four. This result uses the original data preparation protocol. [Holdout results and error analysis](docs/holdout-evaluation.md)

At 23 selected records, the model still captured 17 cases. At 71, the rule captured 19 and the model captured 17. These results describe the same cohort at alternative capacities. The [retention scenarios](docs/retention-scenarios.md) show the capacity comparison, illustrative break-even calculations, and a randomized experiment for measuring the effect of an offer.

![Observed churn cases captured at four outreach capacities.](docs/figures/retention-capacity.png)

## Analysis

1. [Data audit](docs/data-audit.md) documents the source and campaign eligibility. The [data quality report](docs/data-quality.md) checks every field, documents repeated row blocks, and compares the outreach rankings after retaining one row per exact match in development.
2. [Exploration and split](docs/exploratory-analysis.md) describes the active development and test cohorts. The [segment analysis](docs/development-segments.md) and [correlation analysis](docs/development-associations.md) examine what distinguishes customers who leave without a complaint.
3. [Outreach baselines](docs/retention-baselines.md) compare random selection and complaint-first policies at the same capacity.
4. [Logistic regression](docs/logistic-regression.md) compares the four-feature model with call duration and a mid-volume usage flag as additions. Model selection uses five grouped development folds.
5. [Holdout evaluation](docs/holdout-evaluation.md) and [retention scenarios](docs/retention-scenarios.md) report the result at the 10% capacity and translate the rankings into campaign questions.
6. [Complaint signal](docs/complaint-signal.md) measures the field's contribution across all prepared development records and compares thresholds at several recall targets.
7. [Model for customers without a complaint](docs/no-complaint-model.md) tests whether training within that group improves ranking or flags fewer records at the same churn capture.
8. [Feature analysis without a complaint](docs/no-complaint-features.md) reviews the full field set, profiles shared errors, and compares one input change at a time.

## Reproduce

The project was verified with Python 3.14. Use the original **Iranian Churn** download from UCI. The source describes features from months 1–9 and the churn outcome at the end of month 12. Dataset license is CC BY 4.0. [UCI dataset and attribution](https://doi.org/10.24432/C5JW3Z)

From the repository root, run these commands to download the data and reproduce the analysis:

```bash
mkdir -p data/raw
curl -fL 'https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip' -o data/raw/iranian-churn.zip
unzip -n data/raw/iranian-churn.zip 'Customer Churn.csv' -d data/raw
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python analysis/01_data_audit.py
.venv/bin/python analysis/check_data_quality.py
.venv/bin/python analysis/explore_training_data.py
.venv/bin/python analysis/profile_churn_segments.py
.venv/bin/python analysis/profile_churn_associations.py
.venv/bin/python analysis/evaluate_baselines.py
.venv/bin/python analysis/evaluate_logistic_models.py
.venv/bin/python analysis/check_preprocessing_sensitivity.py
.venv/bin/python analysis/evaluate_deduplicated.py
.venv/bin/python analysis/evaluate_holdout.py
.venv/bin/python analysis/compare_retention_scenarios.py
.venv/bin/python analysis/evaluate_complaint_signal.py
.venv/bin/python analysis/evaluate_no_complaint_model.py
.venv/bin/python analysis/evaluate_no_complaint_features.py
```

## Limits

The source covers one operator and one observation cohort. Recorded active status serves as a proxy for campaign eligibility and identical feature profiles stay together in each split. The holdout contains 25 churn cases, so one case shifts recall by four percentage points. Estimating prevented churn and campaign returns requires prospective outreach and a comparison group.
