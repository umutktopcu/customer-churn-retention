# Holdout Evaluation at the Outreach Budget

## Evaluation protocol

- **Population.** Use the [reserved test cohort](exploratory-analysis.md#reserve-the-holdout) of 474 records marked active, including 25 observed churn cases. Train the model on all 1,894 development records.
- **Methods.** Compare the selected [four-feature L2 logistic regression](logistic-regression.md) with the [complaint and usage rule](retention-baselines.md). The rule puts complaint records first, then orders the remaining records by increasing distinct called numbers. The model ranks records by its churn score.
- **Budget.** Use the first 47 records from each list. This is 10% of the cohort rounded down. Both rankings use the same seed of `42` to break ties.
- **Measures.** Use the observed churn cases captured as the primary outcome. Report precision, recall, overlap between the two lists' captured cases, and the breakdown by complaint status. A change of one captured case shifts recall by four percentage points in this cohort.

## Reproduce the comparison

After completing the [data and environment setup](exploratory-analysis.md#reproduce-the-analysis), run:

```bash
.venv/bin/python analysis/evaluate_holdout.py
```
