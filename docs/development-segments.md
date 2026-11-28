# Churn Patterns in the Development Cohort

The development cohort contains 100 churn cases. Of these, **52 came from 1,825 records without a complaint**. Usage and subscription history could help prioritize that group once the complaint rule has filled the first part of the outreach list. These results use the development data from the [original split](exploratory-analysis.md#reserve-the-holdout).

## Usage and subscription length without a complaint

Each feature is split into four bands using its 25th, 50th, and 75th percentiles in this group. Equal feature values stay in the same band, so counts can differ across bands. Band boundaries are descriptive and should be tested before they are used in a targeting rule.

| Feature | Band | Records | Churn cases | Churn rate |
| --- | --- | ---: | ---: | ---: |
| Subscription length (months) | Up to 28 | 458 | 25 | 5.46% |
| | 29–35 | 497 | 13 | 2.62% |
| | 36–38 | 438 | 11 | 2.51% |
| | 39 or more | 432 | 3 | 0.69% |
| Seconds of use | Up to 2,485 | 457 | 30 | 6.56% |
| | 2,486–4,198 | 457 | 2 | 0.44% |
| | 4,199–7,150 | 455 | 20 | 4.40% |
| | 7,151 or more | 456 | 0 | 0.00% |
| Distinct called numbers | Up to 15 | 465 | 32 | 6.88% |
| | 16–26 | 473 | 17 | 3.59% |
| | 27–38 | 458 | 3 | 0.66% |
| | 39 or more | 429 | 0 | 0.00% |

![Observed churn by call duration and distinct called numbers among development records without a complaint. Bar labels show churn cases divided by the total number of records in each band.](figures/usage-churn-no-complaint.png)

Fewer distinct called numbers and shorter subscriptions show a consistent ordering of observed churn rates across these bands. Total call duration shows a dip and rebound between the middle bands, so a rule that always assigns higher priority to lower duration would obscure part of the pattern. Zero observed cases in a band still leaves uncertainty about the risk in new customers.

## Related inputs and source definitions

The [association analysis](development-associations.md) compares all non-redundant, varying fields with churn and shows how the inputs relate to each other.

- **Voice usage overlaps.** Seconds of use and call frequency have a Spearman rank correlation of **0.93**. They may capture much of the same behavior, which matters when interpreting a model's individual coefficients.
- **Customer Value needs a definition.** Its rank correlation with SMS frequency is **0.81**. The public source describes it as a calculated value and leaves its formula unspecified. Confirm its definition and availability at campaign time before relying on it. [UCI dataset documentation](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset)
- **Charge Amount needs a range check.** UCI describes the field as an ordinal scale from 0 to 9. In the development CSV, six rows have code `10`. The analysis preserves the published values and records the discrepancy for later preprocessing. [UCI dataset documentation](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset)

## Sensitivity to repeated profiles

Giving each identical feature profile equal weight produces churn rates of **69.12% with a complaint** and **3.00% without one**, compared with **69.57%** and **2.85%** when each row receives equal weight. The association appears under both counting methods. Identical feature values can come from different customers, so the source rows are retained.

## Reproduce the analysis

Complete the [data and environment setup](exploratory-analysis.md#reproduce-the-analysis), then run the script from the repository root. It prints the tables and writes the usage figure.

```bash
.venv/bin/python analysis/profile_churn_segments.py
```
