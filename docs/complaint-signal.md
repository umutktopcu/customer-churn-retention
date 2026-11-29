# How Much Does the Complaint Field Add?

Adding recorded complaints improved average precision across the full development rankings from **0.512 to 0.747**. To capture at least 80% of observed churn cases, the model with the complaint field flagged **350 records**, versus **618** for the model without it in the threshold comparison.

## Comparison setup

The [prepared development data](data-quality.md#prepared-data-for-subsequent-experiments) contains 1,733 records. Among the 68 with a recorded complaint, 47 later churned (69.1%). Among the 1,665 without a complaint, 50 later churned (3.0%). These are observed rates within this dataset.

Each fold fits the logistic models on 1,386 or 1,387 records and scores the other 346 or 347. Every record receives a score from a model fitted on other folds. Both models use the same pipeline and hyperparameters. The three-feature model uses distinct called numbers, subscription length, and SMS frequency. The four-feature model adds `Complains`.

The complaint-only rule prioritizes records with a complaint. The complaint-and-usage rule then ranks records without a complaint by fewest distinct called numbers. Both rules preserve equal priority for ties when measuring ranking quality. A shared seeded order resolves ties only when constructing a fixed-size outreach list.

## Ranking quality across all records

Average precision summarizes how much precision the ranking maintains as recall increases. Precision is the share of flagged records that churned. Recall is the share of all observed churn cases the model caught. Average precision uses the full ranking and is averaged across the five validation folds here.

| Method | All records | Records without complaint |
| --- | ---: | ---: |
| Complaint only | 0.372 | 0.030 |
| Complaint and usage rule | 0.483 | 0.125 |
| Logistic regression without complaint | 0.512 | 0.431 |
| Four-feature logistic regression | **0.747** | **0.433** |

Adding the complaint field improved average precision in all five folds. The two logistic models performed similarly within the group without a complaint, where the complaint value is constant. The remaining three features provide most of the ranking information within that group.

## Trade-offs at different score thresholds

A lower score threshold flags more records and can catch more observed churn cases. The table uses the highest threshold that reaches each illustrative recall target on the pooled validation scores. Scores are shown rounded.

| Recall target | Model inputs | Score threshold | Flagged | Churn caught | Churn missed | False alarms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 70% | Four features | 0.16977 | 110 | 68 | 29 | 42 |
| 70% | Without complaint | 0.05883 | 455 | 68 | 29 | 387 |
| 80% | Four features | 0.04813 | 350 | 78 | 19 | 272 |
| 80% | Without complaint | 0.03728 | 618 | 78 | 19 | 540 |
| 90% | Four features | 0.01566 | 659 | 88 | 9 | 571 |
| 90% | Without complaint | 0.02203 | 821 | 88 | 9 | 733 |

For the four-feature model, moving from the 70% to the 80% target catches 10 more churn cases and adds 230 false alarms. Choosing an operating threshold requires a decision about the acceptable number or cost of false alarms relative to missed churn. These illustrative thresholds use development outcomes and scores from five fitted models. A selected threshold requires separate validation before use, and treating scores as probabilities requires a calibration check.

## Outreach examples at fixed list sizes

The 10% outreach example selects 34 records per fold after rounding down, or 170 in total. The list illustrates how the rankings behave when a team wants to select the same number of records with each method.

| Method | Churn captured / 97 | With complaint / 47 | Without complaint / 50 | Precision |
| --- | ---: | ---: | ---: | ---: |
| Complaint only | 49 | 47 | 2 | 28.82% |
| Complaint and usage rule | 63 | 47 | 16 | 37.06% |
| Logistic regression without complaint | 50 | 25 | 25 | 29.41% |
| Four-feature logistic regression | **73** | **47** | **26** | **42.94%** |

The complaint-only rule and the three-feature model captured similar totals and reached different segments. The complaint-only rule gave every record without a complaint the same priority. The three-feature model captured 25 cases in each segment. All 50 churn cases it captured also appeared on the four-feature model's list.

The four-feature model captured more cases than the three-feature model in every fold. Its gains were 3, 6, 2, 5, and 7 cases. Compared with the complaint-and-usage rule, it found 12 cases the rule missed and missed 2 the rule found, for a net gain of 10. Both changes occurred among records without a complaint.

The table below applies four cutoffs to the same rankings as the outreach list grows.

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
