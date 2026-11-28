# Feature Associations in the Development Cohort

Spearman's rank correlation measures whether higher values of one field tend to occur with higher or lower values of another. For `Churn`, a positive value means higher feature values tend to accompany the churn label. With binary fields, the sign depends on the coding. Here a complaint is `1` and the contractual tariff has the higher code (`2`). Spearman measures monotonic association. Patterns such as a dip and rebound can be clearer in [banded results](development-segments.md#usage-and-subscription-length-without-a-complaint). [SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html) · [UCI data dictionary](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset)

## Association with churn

The full development set contains 1,894 records and 100 churn cases. The subset without a complaint contains 1,825 records and 52 churn cases. `Status` is fixed in the active cohort, and the `Age` field reproduces the same ordering as `Age Group`. Within the no-complaint subset, `Complains` is also fixed, so its correlation is undefined.

| Feature | All development records | No complaint |
| --- | ---: | ---: |
| Complaint | +0.559 | n/a |
| Distinct called numbers | −0.221 | −0.169 |
| Customer value | −0.194 | −0.156 |
| Call duration | −0.183 | −0.124 |
| Subscription length | −0.181 | −0.117 |
| Call frequency | −0.171 | −0.118 |
| SMS frequency | −0.153 | −0.137 |
| Age group | −0.069 | −0.061 |
| Contractual tariff | −0.048 | −0.056 |
| Call failures | −0.035 | −0.038 |
| Charge band | −0.033 | −0.048 |

Complaint has the largest observed association with churn. Distinct called numbers rank highest by absolute correlation among the remaining fields in both populations. The ordering identifies candidates for evaluation. Predictive value needs a comparison against the same contact budget, and campaign effects require intervention data.

## Association between input fields

![Lower triangle of the development cohort Spearman correlation matrix, including churn. Red shows positive correlations and blue shows negative correlations.](figures/development-correlations.png)

| Pair | Spearman correlation |
| --- | ---: |
| Call duration and call frequency | +0.928 |
| SMS frequency and customer value | +0.810 |
| Call frequency and distinct called numbers | +0.731 |
| Call failures and charge band | +0.687 |
| Call duration and distinct called numbers | +0.658 |

The voice usage measures share information. A later model comparison can test whether the extra fields improve the ranking. Customer Value is included here to describe its relationship to other fields. Confirm its definition before using it as a scoring input.

## Reproduce the analysis

Complete the [data and environment setup](exploratory-analysis.md#reproduce-the-analysis), then run the script from the repository root to print both tables and regenerate the correlation matrix.

```bash
.venv/bin/python analysis/profile_churn_associations.py
```
