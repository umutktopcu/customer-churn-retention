# Retention Outreach Baselines

The development cohort contains 1,894 records and 100 observed churn cases. The evaluation partitions those records into five folds with similar churn rates and keeps identical profiles together. Each record is evaluated in one fold. The [reserved test split](exploratory-analysis.md#reserve-the-holdout) is for final model evaluation.

## Contact rules and budget

Each rule ranks the records in a fold and contacts at most 10%. Rounding the budget down gives 37 contacts in each fold and 185 total. Contact counts are defined for dataset records.

- **Random selection** shuffles each fold with a fixed seed and selects the first 37 records.
- **Complaint first** moves records with a complaint to the top and keeps the same shuffled order within each complaint category. The remaining capacity goes to customers without a recorded complaint.

The complaint rule comes from the [development data exploration](exploratory-analysis.md#initial-development-findings). Both rules create the contact list before using the churn labels to count the cases captured.

## Development results

| Rule | Contacts | Churn cases captured | Precision at budget | Recall at budget |
| --- | ---: | ---: | ---: | ---: |
| Random selection | 185 | 8 | 4.32% | 8.00% |
| Complaint first | 185 | 51 | 27.57% | 51.00% |

Precision divides the cases captured by the number of contacts. Recall divides the cases captured by the total number of churn cases in the development cohort. With a fixed budget, the captured case count directly measures the difference between the two lists.

The random draw captured 8 cases. Its expected count is 9.77, calculated by summing each fold's contact budget multiplied by that fold's churn rate. The reported lists use a single fixed ordering per fold, so results may vary with different ordering among equally ranked records. The complaint-first rule captured 43 additional cases in this comparison. A campaign experiment is required to measure how many customers could be retained after contact.

## Reproduce the comparison

After completing the [data and environment setup](exploratory-analysis.md#reproduce-the-analysis), run the following command from the repository root:

```bash
.venv/bin/python analysis/evaluate_baselines.py
```
