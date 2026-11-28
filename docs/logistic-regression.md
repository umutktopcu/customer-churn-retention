# Logistic Regression for Retention Outreach

Two L2-regularized logistic models were compared with the [strongest outreach rule](retention-baselines.md#development-results). The rule prioritizes complaints and fills the remaining capacity with records that have fewer distinct called numbers. The objective is to capture more observed churn cases with the same number of contacts.

## Model inputs and validation

The four-feature model uses complaint status, distinct called numbers, subscription length, and SMS frequency. The five-feature model adds total call duration. Both models use the same L2 penalty strength (`C=1.0`). `StandardScaler` learns the mean and scale of each field inside each training fold. The fitted scaler then transforms that fold's validation records before scoring.

The models and rule use the same five [grouped development folds](exploratory-analysis.md#reserve-the-holdout) and 37 contacts per fold. Within each fold, a model fits on four parts, ranks the remaining part by its churn score, and selects the first 37 records. Tied scores preserve the same seeded order used by the baseline. Final evaluation is reserved for the separate holdout.

## Development performance

| Method | Contacts | Churn captured | Precision at budget | Recall at budget | Captured without a complaint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complaint then distinct numbers | 185 | 66 | 35.68% | 66.00% | 18 |
| Logistic regression with four features | 185 | 75 | 40.54% | 75.00% | 27 |
| Logistic regression with call duration | 185 | 75 | 40.54% | 75.00% | 27 |

| Fold | Rule | Four features | With call duration |
| --- | ---: | ---: | ---: |
| 1 | 11 | 12 | 12 |
| 2 | 16 | 17 | 17 |
| 3 | 14 | 16 | 16 |
| 4 | 13 | 14 | 14 |
| 5 | 12 | 16 | 16 |

Each model captured 11 churn cases missed by the rule and missed 2 cases the rule caught, for a net gain of 9. Both models found 27 of the 52 churn cases without a complaint. They missed the other 25. Adding call duration changed one contact across the five folds without changing which churn cases were captured.

The four-feature model is the candidate for holdout evaluation. It matched the five-feature model's captured case count in every development fold. The feature choices came from exploration of this development cohort, so the grouped results support model selection and the holdout supplies a separate comparison. Groups use all published input fields. Records that differ in unused fields can still share identical model inputs. The source has no customer identifier to resolve those matches. [Data audit](data-audit.md#initial-findings)

## Reproduce the comparison

After completing the [data and environment setup](exploratory-analysis.md#reproduce-the-analysis), run:

```bash
.venv/bin/python analysis/evaluate_logistic_models.py
```
