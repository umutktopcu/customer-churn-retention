# Original Development and Test Split

The main analysis uses the 2,368 records marked active (`Status = 1`) as a proxy for customers eligible for retention outreach. The exact timing and operational definition of `Status` are unclear. Within this cohort, 125 records are labeled as churn. They represent 121 distinct profiles across the published feature fields. [Data audit](data-audit.md)

## Reserve the holdout

An identical profile has the same values across all original feature columns. The script assigns each profile to a single partition and uses the first fold of a five-fold `StratifiedGroupKFold` split with seed `42` as the holdout. Stratification keeps the share of churn cases similar across partitions while respecting the profile boundaries. The remaining four folds form the development data. [Scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

| Partition | Records | Churn cases | Churn rate |
| --- | ---: | ---: | ---: |
| Development | 1,894 | 100 | 5.28% |
| Reserved test | 474 | 25 | 5.27% |

The [published holdout evaluation](holdout-evaluation.md) uses this original split. With 25 churn cases, one additional case found changes holdout recall by four percentage points. Subsequent experiments use the [prepared development data](data-quality.md#prepared-data-for-subsequent-experiments) and retain the original split for historical comparisons.

## Initial development findings

| Segment | Records | Churn cases | Churn rate |
| --- | ---: | ---: | ---: |
| No complaint | 1,825 | 52 | 2.85% |
| Complaint recorded | 69 | 48 | 69.57% |
| Pay-as-you-go plan | 1,702 | 96 | 5.64% |
| Contractual plan | 192 | 4 | 2.08% |

Customer complaints show a strong association with churn in the development cohort. The complaint rate is based on 69 records, and the contractual plan rate includes only four churn cases. These are descriptive comparisons. Estimating the effect of addressing a complaint or changing a plan would require intervention data.

The [segment analysis](development-segments.md) examines the 52 churn cases without a complaint, checks relationships among input fields, and tests how repeated profiles affect the complaint rates.

## Reproduce the analysis

Download the original CSV using the [data audit instructions](data-audit.md#source-and-reproduction). The split was verified with Python 3.14 and the versions in `requirements.txt`. From the repository root, run:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis/explore_training_data.py
```
