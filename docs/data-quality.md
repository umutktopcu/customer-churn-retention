# Data Quality and Preprocessing

The original UCI file has 3,150 records and 14 fields. The audit normalizes header whitespace when reading the file and preserves the source values on disk. UCI describes the inputs as aggregates from months 1–9 and records `Churn` at the end of month 12. Field availability in a live campaign would need confirmation against the original event timestamps and eligibility rules. [UCI Iranian Churn data dictionary](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset)

## Field checks and handling

The audit checks the expected headers, missing fields, numeric parsing, finite values, integer count domains, and known category codes. Every field passed these checks. Source discrepancies appear as review flags in the next section. Ranges below describe this CSV.

| Field | Type and observed values | Handling |
| --- | --- | --- |
| `Call Failure` | Count, 0–36 | Preserve zero and positive counts. Review how failed calls are counted before deriving a failure rate. |
| `Complains` | Binary, 0 or 1 | Preserve the indicator. The dataset describes whether a complaint was recorded. |
| `Subscription Length` | Months, 3–47 | Preserve the measured duration. |
| `Charge Amount` | Ordered code, 0–10 | Preserve the original codes. Seven `10` values fall outside the documented 0–9 range. |
| `Seconds of Use` | Seconds, 0–17,090 | Preserve the count. Check agreement between zero duration and zero reported calls. |
| `Frequency of use` | Call count, 0–255 | Preserve the count. Confirm its event definition before dividing another call measure by it. |
| `Frequency of SMS` | Message count, 0–522 | Preserve zero and positive counts. |
| `Distinct Called Numbers` | Count, 0–97 | Preserve the count and flag rows where it exceeds reported calls. |
| `Age Group` | Ordered group, 1–5 | Represents five age groups. The paired `Age` field has the same ordering. |
| `Tariff Plan` | Category, 1 or 2 | Preserve the plan category. `1` is pay-as-you-go and `2` is contractual. |
| `Status` | Category, 1 or 2 | Use `1` as a proxy for outreach eligibility. The precise measurement date and operational criteria are unspecified. |
| `Age` | 15, 25, 30, 45, or 55 | These values map one-to-one to `Age Group` in this file. One representation is sufficient for a future feature comparison. |
| `Customer Value` | Calculated numeric value, 0–2,165.28 | Preserve the value. Its formula and meaning as a contribution measure are unspecified. |
| `Churn` | Binary outcome, 0 or 1 | Use it as the label and keep it outside the feature set. |

## Review flags and repeated profiles

| Check | Full CSV | Recorded active | Original development | Prepared development |
| --- | ---: | ---: | ---: | ---: |
| Records | 3,150 | 2,368 | 1,894 | 1,733 |
| Distinct profiles across all input fields | 2,836 | 2,166 | 1,733 | 1,733 |
| Profiles with multiple rows | 162 | 109 | 88 | 0 |
| Exact repeats beyond the first matching row | 300 | 202 | 161 | 0 |
| Identical input profiles with both outcome labels | 14 | 0 | 0 | 0 |
| Undocumented charge code `10` | 7 | 7 | 6 | 6 |
| Distinct called numbers exceed reported calls | 120 | 73 | 58 | 52 |
| Call failures exceed reported calls | 3 | 0 | 0 | 0 |

Zero reported calls and zero call duration agree across all records. The 120 rows with more distinct numbers than reported calls would violate a subset relationship if the two fields covered the same events. The public documentation leaves the counting rules unclear. This affects a current model input. Of the 52 flagged records in prepared development, one has the churn label. A distinct-numbers-per-call feature or permanent correction would require the source definitions.

An upper-tail check compares the median, 99th percentile, and maximum for each development measurement. For example, the number of distinct called numbers has a median of 26, a 99th percentile of 82, and a maximum of 97. The source supplies no upper limit for that count, so the distribution alone gives no evidence that 97 is an error. Zero calls also accompany zero duration in all 154 such records in the full CSV. Preserve recorded zeros and large values unless the source provides a rule or a corrected value.

## Ordered repeats and the cleaning decision

The CSV contains two examples of a block of 22 distinct rows appearing again with identical values and in the same order. Lines 952–973 match lines 1002–1023 and lines 1052–1073 match lines 2052–2073, counting the header as line 1. Of the 300 excess rows, 268 (89.3%) match an earlier row exactly 50, 950, or 1,000 lines away. These offsets describe patterns observed in the file.

For example, lines 2135, 3085, and 3135 all record 244 calls, 16,380 seconds of use, 82 distinct called numbers, 7 texts, and identical values for every other field. Call count and duration in this example are both above the 99th percentile of the development cohort. Single matches can occur across customers, especially with little or no usage. The ordered blocks support treating excess rows as repeated records for this analysis. Customer identity remains unresolved because the CSV has no customer identifier.

For the revised development analysis, retain the first row from each exact match across all 14 fields, including `Churn`. This preserves both outcomes when inputs match and outcomes differ. All 14 such profiles in the full CSV are outside the active cohort. The raw file is preserved, and the published holdout uses the original protocol.

| Cohort | Original rows | Excess rows | Rows after deduplication | Churn cases before → after |
| --- | ---: | ---: | ---: | ---: |
| Full CSV | 3,150 | 300 | 2,850 | 495 → 446 |
| Recorded active | 2,368 | 202 | 2,166 | 125 → 121 |
| Development | 1,894 | 161 | 1,733 | 100 → 97 |

The comparison keeps the existing five grouped development folds and deduplicates within each partition. Identical input profiles still stay together. Every method ranks the same deduplicated validation records and can select 34 per fold, for 170 selections in total. Fitting the same model with and without repeated training rows isolates the effect of training deduplication on these validation lists.

| Method | Churn cases captured out of 97 | Captured without a complaint | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Complaint and usage rule | 63 | 16 | 37.06% | 64.95% |
| Logistic regression, all training rows | 73 | 26 | 42.94% | 75.26% |
| Logistic regression, deduplicated training | 73 | 26 | 42.94% | 75.26% |
| Logistic regression, deduplicated training with flagged counts excluded | 73 | 26 | 42.94% | 75.26% |

Deduplicating the training rows changed two selections across the five folds and preserved the same 73 captured cases. The model captured 10 more churn cases without a complaint than the rule and matched it among records with a complaint. Excluding rows with more distinct called numbers than reported calls from deduplicated training changed none of the 170 selections. This supports retaining the flagged counts under the current protocol. With fewer evaluation rows, the earlier 185-selection result and this 170-selection result describe different evaluation lists.

## Earlier training-only sensitivity checks

Both experiments use the existing four-feature logistic model, the same five grouped development folds, and 37 selections per fold. Each experiment changes training only. The validation records and the original holdout definition stay fixed.

1. **Equal profile weight.** For a training profile with `n` matching rows, each row gets a weight proportional to `1 / n`. The weights are normalized to have a mean of one and applied to both feature scaling and model fitting. [StandardScaler sample weights](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
2. **Exclude flagged training records.** Remove training rows where distinct called numbers exceed reported calls. This tests sensitivity to rejecting the discrepancy. The original values and all validation records remain available.

| Training treatment | Cases captured out of 100 | Selections replaced vs. reference | Churn cases gained | Churn cases lost |
| --- | ---: | ---: | ---: | ---: |
| One weight per row, all records | 75 | — | — | — |
| Equal total weight per profile | 76 | 1 | 1 | 0 |
| Exclude flagged training records | 76 | 1 | 1 | 0 |

Each alternative improved one development fold by one case and tied in the other four. The exclusion removed 41–52 training rows per fold. Both alternatives are sensitive to a single position near the cutoff. The revised development approach gives each retained row equal weight and keeps the flagged counts pending clarification of the source definitions. The frequency mismatch and the meaning of activity status remain questions for the data owner.

## Prepared data for subsequent experiments

Use `split_active_customers` followed by `prepare_development` in `analysis/explore_training_data.py`. The prepared development data contains 1,733 rows and 97 churn cases. Every row appears in validation once across the five folds, and the original source indices identify the rows. The fold assignment returned alongside the data is split metadata. Model inputs exclude `Churn` and the split metadata, and learned transformations such as scaling are fitted within each training fold.

The prepared data uses normalized headers and preserves observed values, including zeros, documented extreme values, and the flagged counts. The checks found no missing values requiring imputation. Recorded activity remains an eligibility proxy. The original holdout already informed the published result, so it serves as a historical comparison for subsequent experiments. An independent estimate for a revised model requires a new evaluation cohort.

## Reproduce the checks

Use the [data and environment setup](../README.md#reproduce), then run:

```bash
.venv/bin/python analysis/01_data_audit.py
.venv/bin/python analysis/check_data_quality.py
.venv/bin/python analysis/check_preprocessing_sensitivity.py
.venv/bin/python analysis/evaluate_deduplicated.py
```
