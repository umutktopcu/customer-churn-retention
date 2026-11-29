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

| Check | Full CSV | Recorded active | Development |
| --- | ---: | ---: | ---: |
| Records | 3,150 | 2,368 | 1,894 |
| Distinct profiles across all input fields | 2,836 | 2,166 | 1,733 |
| Profiles with multiple rows | 162 | 109 | 88 |
| Exact repeats beyond the first matching row | 300 | 202 | 161 |
| Identical input profiles with both outcome labels | 14 | 0 | 0 |
| Undocumented charge code `10` | 7 | 7 | 6 |
| Distinct called numbers exceed reported calls | 120 | 73 | 58 |
| Call failures exceed reported calls | 3 | 0 | 0 |

Zero reported calls and zero call duration agree across all records. The 120 rows with more distinct numbers than reported calls would violate a subset relationship if the two fields covered the same events. The public documentation leaves the counting rules unclear. This affects a current model input, so it matters more to the current model than the charge code discrepancy. Preserve the raw counts and request the source definitions before deriving a distinct-numbers-per-call feature or making a permanent correction. Of the 58 flagged development records, one has the churn label.

The CSV has no customer identifier. Identical rows can come from different customers with the same observed values. All rows are retained in the primary analysis, and identical original input profiles stay together in development and validation splits. The 14 profiles with conflicting outcomes are in the non-active records. For the active cohort, the retained training weights are checked below.

An upper-tail check compares the median, 99th percentile, and maximum for each development measurement. For example, the number of distinct called numbers has a median of 26, a 99th percentile of 82, and a maximum of 97. The source supplies no upper limit for that count, so the distribution alone gives no evidence that 97 is an error. Zero calls also accompany zero duration in all 154 such records in the full CSV. Preserve recorded zeros and large values unless the source provides a rule or a corrected value.

## Do these preprocessing choices change the outreach list?

Both experiments use the existing four-feature logistic model, the same five grouped development folds, and 37 selections per fold. Each experiment changes training only. The validation records and the original holdout definition stay fixed.

1. **Equal profile weight.** For a training profile with `n` matching rows, each row gets a weight proportional to `1 / n`. The weights are normalized to have a mean of one and applied to both feature scaling and model fitting. [StandardScaler sample weights](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
2. **Exclude flagged training records.** Remove training rows where distinct called numbers exceed reported calls. This tests sensitivity to rejecting the discrepancy. The original values and all validation records remain available.

| Training treatment | Cases captured out of 100 | Selections replaced vs. reference | Churn cases gained | Churn cases lost |
| --- | ---: | ---: | ---: | ---: |
| One weight per row, all records | 75 | — | — | — |
| Equal total weight per profile | 76 | 1 | 1 | 0 |
| Exclude flagged training records | 76 | 1 | 1 | 0 |

Each alternative improved one development fold by one case and tied in the other four. The exclusion removed 41–52 training rows per fold. Both alternatives are sensitive to a single position near the cutoff. The primary preprocessing choice retains the source data and uses one training weight per row. The frequency mismatch and the meaning of activity status remain questions for the data owner. These development checks do not yield a new holdout estimate.

## Reproduce the checks

Use the [data and environment setup](../README.md#reproduce), then run:

```bash
.venv/bin/python analysis/check_data_quality.py
.venv/bin/python analysis/check_preprocessing_sensitivity.py
```
