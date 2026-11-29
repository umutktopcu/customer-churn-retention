# Iranian Churn Data Audit

Can a telecom retention team find more future churn cases in a contact list capped at 10% of eligible customers? The UCI dataset describes customer attributes from months 1–9 and records churn status at the end of month 12. The 10% cap is a scenario assumption. [UCI Iranian Churn dataset](https://doi.org/10.24432/C5JW3Z)

## Source and reproduction

Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Dataset documentation](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset)

From the repository root, download the [original UCI ZIP archive](https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip), then run the following commands. The audit uses the Python standard library.

```bash
mkdir -p data/raw
unzip /path/to/iranian-churn-dataset.zip 'Customer Churn.csv' -d data/raw
python3 analysis/01_data_audit.py
```

SHA-256 for the original CSV: `90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1`

## Initial findings

The [data quality report](data-quality.md) adds field-level checks, documents source inconsistencies, and tests preprocessing choices on the development data.

- The CSV contains 3,150 records and 14 columns, with 13 features and the `Churn` label. No blank fields were found. `Churn = 1` appears in 495 records (15.71%).
- An additional 300 rows exactly match an earlier row. Across 162 groups with identical features, 14 groups contain both churn labels. The published CSV has no customer ID, so identical values alone cannot establish whether records represent the same customer. Preserve these rows and evaluate splitting by identical feature profiles before training.
- The CSV contains `Age` and `Age Group`. They encode the same five groups in this file. `Customer Value` is supplied as a calculated field, and the public documentation does not specify its formula. Its availability at scoring time needs confirmation before model use.

## Status and campaign eligibility

UCI codes `Status` as `1` for active and `2` for non-active. The counts describe observed churn at the end of month 12 within each recorded status group.

| Recorded status | Churn cases | Total records | Churn rate |
| --- | ---: | ---: | ---: |
| Active | 125 | 2,368 | 5.28% |
| Non-active | 370 | 782 | 47.31% |

The available documentation does not specify the exact measurement date or operational criteria for `Status`. A genuinely eligible outreach list requires confirmation that customers can still be contacted and retained at scoring time. For the next stage, the proposed cohort is the 2,368 records marked active, with recorded activity treated as a proxy for eligibility. This cohort has 125 churn cases, so the number of positives in evaluation will matter.
