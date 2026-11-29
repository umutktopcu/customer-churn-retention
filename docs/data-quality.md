# Data Quality and Preprocessing

**Two blocks of 22 distinct records repeat in the same order.** Based on that pattern, we kept one row per exact match. The prepared development set contains **1,733 records and 97 observed churn cases**.

[Repeat evidence](#ordered-repeats-and-the-cleaning-decision) · [Validation results](#effect-on-outreach-rankings) · [Field audit](#field-audit) · [Reproduce](#reproduce-the-checks)

## Ordered repeats and the cleaning decision

Each pair below contains the same 22 distinct rows in the same order. Line numbers include the header as line 1.

| First occurrence | Repeated block | Distance |
| --- | --- | ---: |
| Lines 952–973 | Lines 1002–1023 | 50 rows |
| Lines 1052–1073 | Lines 2052–2073 | 1,000 rows |

Across the CSV, **268 of the 300 excess rows (89.3%)** match an earlier row exactly 50, 950, or 1,000 lines away. The pattern also appears at high usage. Lines 2135, 3085, and 3135 agree across all 14 fields, including 244 calls, 16,380 seconds of use, 82 distinct numbers, and 7 texts. Both call count and duration exceed the 99th percentile of the original development set.

**Decision.** Keep the first occurrence when all 14 fields match, including `Churn`. This preserves both outcomes when input profiles match and labels differ. The CSV has no customer identifier, so individual identities remain unknown. The ordered patterns support treating the excess rows as file repeats for this analysis.

| Cohort | Rows before → after | Churn cases before → after |
| --- | ---: | ---: |
| Full CSV | 3,150 → 2,850 | 495 → 446 |
| Recorded active | 2,368 → 2,166 | 125 → 121 |
| **Development** | **1,894 → 1,733** | **100 → 97** |

The raw CSV is preserved. The last row of the table describes the data used for the revised development experiments.

## Effect on outreach rankings

The comparison uses the same five grouped development folds and the same deduplicated validation rows for every method. Each method selects 34 records per fold, for 170 selections in total.

| Method | Cases captured | Precision | Recall |
| --- | ---: | ---: | ---: |
| Complaint and usage rule | 63 of 97 | 37.06% | 64.95% |
| Four-feature logistic regression | **73 of 97** | **42.94%** | **75.26%** |

Among records without a complaint, the model captured **26** cases and the rule captured **16**. Both methods captured 47 cases with a recorded complaint.

### Sensitivity to training choices

Both checks use the same validation rows and change only the model's training data. The reference model uses deduplicated training rows and retains the flagged counts.

| Change to training data | Selections changed | Churn cases captured |
| --- | ---: | ---: |
| Keep exact repeats | 2 of 170 | Same 73 cases |
| Exclude rows where distinct numbers exceed reported calls | 0 of 170 | Same 73 cases |

<details>
<summary>Earlier checks on the original development data</summary>

These checks used all original validation rows and 37 selections per fold, for 185 selections in total. The outcomes describe a different validation cohort and list size from the prepared-data comparison.

| Training treatment | Cases captured out of 100 | Selections changed |
| --- | ---: | ---: |
| One weight per row, all records | 75 | Reference |
| Equal total weight per input profile | 76 | 1 |
| Exclude flagged training records | 76 | 1 |

In the equal-profile check, each row receives weight proportional to `1 / n`, where `n` is the count of matching training rows. Weights are normalized to mean one and applied to scaling and model fitting. The exclusion check removed 41–52 training rows per fold. Each alternative gained one captured case in one fold and tied in the other four. [StandardScaler sample weights](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)

</details>

## Prepared data for subsequent experiments

Use `split_active_customers` followed by `prepare_development` in `analysis/explore_training_data.py`. The split assigns every retained row to validation once across five folds and keeps identical input profiles together. The original row index identifies the source record. `Churn` is the outcome, fold membership is split metadata, and scaling is fitted within each training fold.

The published holdout uses the [original protocol](holdout-evaluation.md) and serves as a historical comparison. An independent estimate for a revised model requires a new evaluation cohort.

## Field audit

The original file contains 3,150 rows and 14 fields. The audit normalizes header whitespace and checks required columns, blanks, finite numeric values, integer counts, and category codes. All fields passed these checks. There were no missing values to impute. UCI describes the inputs as aggregates from months 1–9 and records churn at the end of month 12. [UCI Iranian Churn data dictionary](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset)

| Check or source flag | Full CSV | Active | Dev. before | Dev. after |
| --- | ---: | ---: | ---: | ---: |
| Distinct input profiles | 2,836 | 2,166 | 1,733 | 1,733 |
| Profiles with multiple rows | 162 | 109 | 88 | 0 |
| Extra exact rows | 300 | 202 | 161 | 0 |
| Input profiles with both outcome labels | 14 | 0 | 0 | 0 |
| Undocumented charge code `10` | 7 | 7 | 6 | 6 |
| Distinct numbers exceed reported calls | 120 | 73 | 58 | 52 |
| Call failures exceed reported calls | 3 | 0 | 0 | 0 |

The prepared development data retains the **52 flagged call-count records**, including one with observed churn. The source leaves the counting rules unclear, so correcting the counts or deriving a distinct-numbers-per-call ratio would require the source definitions. We also retained zeros and large values. All 154 rows with zero reported calls have zero usage duration. In the original development data, distinct called numbers have a median of 26, a 99th percentile of 82, and a maximum of 97.

### Field definitions and treatment

| Field | Observed values | Treatment |
| --- | --- | --- |
| `Call Failure` | Count, 0–36 | Keep counts. A failure rate needs the source event definition. |
| `Complains` | Binary, 0 or 1 | Keep the recorded complaint indicator. |
| `Subscription Length` | Months, 3–47 | Keep the recorded duration. |
| `Charge Amount` | Ordered code, 0–10 | Keep code `10` flagged. The documented range is 0–9. |
| `Seconds of Use` | Seconds, 0–17,090 | Keep usage duration, including zeros. |
| `Frequency of use` | Call count, 0–255 | Keep the reported count. |
| `Frequency of SMS` | Message count, 0–522 | Keep the reported count. |
| `Distinct Called Numbers` | Count, 0–97 | Keep counts and flag those above reported calls. |
| `Age Group` | Ordered group, 1–5 | Keep the source codes. `Age` encodes the same groups. |
| `Tariff Plan` | Category, 1 or 2 | Keep plan codes. `1` is pay-as-you-go and `2` is contractual. |
| `Status` | Category, 1 or 2 | Use `1` as the eligibility proxy. The exact timing and criteria are unspecified. |
| `Age` | 15, 25, 30, 45, 55 | Keep the original field. One age representation is sufficient for modeling. |
| `Customer Value` | Calculated value, 0–2,165.28 | Keep the source value. Its formula and relationship to contribution margin are unspecified. |
| `Churn` | Binary outcome, 0 or 1 | Use as the observed label. |

## Reproduce the checks

Download the original CSV and install the pinned dependencies. [Data and environment setup](../README.md#reproduce)

```bash
.venv/bin/python analysis/01_data_audit.py
.venv/bin/python analysis/check_data_quality.py
.venv/bin/python analysis/check_preprocessing_sensitivity.py
.venv/bin/python analysis/evaluate_deduplicated.py
```
