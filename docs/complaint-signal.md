# How Much Does the Complaint Field Add?

Removing the complaint field from the four-feature logistic model reduced churn captured from **73 to 50 of 97 cases** at the same outreach capacity. Of the 23 cases lost, 22 had a recorded complaint. The model without the field still found **25 of 50** churn cases among records without a complaint.

## Comparison setup

The [prepared development data](data-quality.md#prepared-data-for-subsequent-experiments) contains 1,733 records. Among the 68 with a recorded complaint, 47 later churned (69.1%). Among the 1,665 without a complaint, 50 later churned (3.0%). These are observed rates within this dataset.

Each fold fits the logistic models on roughly 1,386 records and ranks the other 346 or 347. Every record is ranked once by a model fitted on other folds. At the primary capacity of 10%, rounding down within each fold gives 34 selections per fold, or 170 overall. The capacity represents an outreach scenario. The evaluation ranks all records before applying the capacity limit.

Both models use the same pipeline and hyperparameters. The three-feature model uses distinct called numbers, subscription length, and SMS frequency. The four-feature model adds `Complains`. The complaint-only rule puts records with a complaint first and breaks ties with the shared seeded order. The complaint-and-usage rule ranks records without a complaint by fewest distinct called numbers after prioritizing complaints.

## Results at 170 selections

| Method | Churn captured / 97 | With complaint / 47 | Without complaint / 50 | Precision |
| --- | ---: | ---: | ---: | ---: |
| Complaint only | 49 | 47 | 2 | 28.82% |
| Complaint and usage rule | 63 | 47 | 16 | 37.06% |
| Logistic regression without complaint | 50 | 25 | 25 | 29.41% |
| Four-feature logistic regression | **73** | **47** | **26** | **42.94%** |

The complaint-only rule and the three-feature model captured similar totals and reached different segments. The complaint-only rule gave every record without a complaint the same priority. The three-feature model captured 25 cases in each segment. All 50 churn cases it captured also appeared on the four-feature model's list.

The four-feature model captured more cases than the three-feature model in every fold. Its gains were 3, 6, 2, 5, and 7 cases. Compared with the complaint-and-usage rule, it found 12 cases the rule missed and missed 2 the rule found, for a net gain of 10. Both changes occurred among records without a complaint.

## Sensitivity to outreach capacity

The table applies four cutoffs to the same rankings. This shows how the comparison changes as the outreach list grows.

| Nominal capacity | Records selected | Complaint only | Complaint and usage | Logistic without complaint | Four-feature logistic |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5% | 85 | 44 | 48 | 45 | **64** |
| **10%** | **170** | 49 | 63 | 50 | **73** |
| 15% | 258 | 53 | 69 | 53 | **74** |
| 20% | 345 | 58 | 74 | 58 | **79** |

The four-feature model leads across the four tested capacities. Its lead over the complaint-and-usage rule falls from 16 cases at 85 selections to 5 cases at 345. The same 97 observed churn cases underpin all four cutoffs, so they describe sensitivity on the development data. In the subgroup without a complaint, one case changes recall by two percentage points. Treat the one-case difference between the two logistic models in that subgroup as descriptive. The published holdout serves as a historical comparison under the original protocol.

## Reproduce

Use the [data and environment setup](../README.md#reproduce), then run:

```bash
.venv/bin/python analysis/evaluate_complaint_signal.py
```
