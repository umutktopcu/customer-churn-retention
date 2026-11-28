# Holdout Evaluation at the Outreach Capacity

## Evaluation protocol

- **Population.** Use the [reserved test cohort](exploratory-analysis.md#reserve-the-holdout) of 474 records marked active, including 25 observed churn cases. Train the model on all 1,894 development records.
- **Methods.** Compare the selected [four-feature L2 logistic regression](logistic-regression.md) with the [complaint and usage rule](retention-baselines.md). The rule puts complaint records first, then orders the remaining records by increasing distinct called numbers. The model ranks records by its churn score.
- **Capacity.** Select the first 47 records from each list. This is 10% of the cohort rounded down. Both rankings use the same seed of `42` to break ties.
- **Measures.** Use the observed churn cases captured as the primary outcome. Report precision, recall, overlap between the two lists' captured cases, and the breakdown by complaint status. A change of one captured case shifts recall by four percentage points in this cohort.

## Holdout results

| Method | Records selected | Churn captured | Churn missed | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complaint and usage rule | 47 | 15 | 10 | 31.91% | 60.00% |
| Four-feature logistic regression | 47 | 17 | 8 | 36.17% | 68.00% |

The two lists both captured 14 of the 25 churn cases. The model alone captured three, the rule alone captured one, and neither list captured seven. The model's net gain was two cases at the same capacity, or eight percentage points of recall.

## Where the lists differed

| Complaint recorded | Test records | Observed churn | Rule selections | Rule captured | Model selections | Model captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No | 460 | 14 | 33 | 4 | 33 | 6 |
| Yes | 14 | 11 | 14 | 11 | 14 | 11 |

Both methods selected all 14 records with a complaint. The advantage came from how the model ranked customers without a complaint. The difference rests on four churn cases that appeared on only one of the lists, so the size of the gain is uncertain. The test profiles come from the same source cohort, and recorded activity is a proxy for outreach eligibility. These results measure the ability to identify observed churn. A campaign with a comparison group is needed to estimate how many departures the outreach would prevent.

The [retention scenarios](retention-scenarios.md) use these fixed rankings to show what changes at other outreach capacities and how a campaign effect could be measured.

## Reproduce the comparison

After completing the [data and environment setup](exploratory-analysis.md#reproduce-the-analysis), run:

```bash
.venv/bin/python analysis/evaluate_holdout.py
```
