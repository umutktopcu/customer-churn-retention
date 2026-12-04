# Can Churn Scores Be Read as Probabilities?

The two eight-field candidates rank active customers by churn risk. This check compares their raw scores with observed departure rates to see how well a probability interpretation fits this cohort.

## Evaluation design

Score each of the 1,733 prepared development records once using a model fitted on the other four grouped folds. Group the scores into fixed bands of 0–5%, 5–20%, 20–50%, 50–80%, and 80–100%. For each band, compare its average score with the share of records that departed. Each band includes scores at its upper boundary. The record and departure counts give the context for interpreting differences in smaller bands. [Scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html#calibration-curves)

Report the Brier loss, the average squared distance from the raw score to the observed binary outcome, and compare it with a constant-score baseline that uses each training fold's churn rate. Lower is better. The loss reflects both score reliability and how well predictions distinguish outcomes, so the band comparisons are needed to assess calibration. [Scikit-learn on probability scores and calibration](https://scikit-learn.org/stable/modules/calibration.html)

## Results

There were 97 observed departures, a rate of **5.60%**. The overall average scores of both candidates came close to that rate.

| Candidate | Average score | Brier loss |
| --- | ---: | ---: |
| Training prevalence baseline | 5.60% | 0.05284 |
| XGBoost | 5.34% | 0.02056 |
| TabPFN-2 | 5.51% | 0.00743 |

TabPFN-2 had lower Brier loss in all five folds. Its mean squared error on the 97 departures was 0.09667 versus 0.33194 for XGBoost. On the 1,636 records that stayed, the errors were close at 0.00213 and 0.00210, respectively.

![Calibration chart comparing the mean score and observed departure rate of each score band. Larger markers represent more records.](figures/churn-score-calibration.png)

| Candidate | Score band | Records | Departures | Average score | Observed rate |
| --- | --- | ---: | ---: | ---: | ---: |
| XGBoost | 0–5% | 1,445 | 7 | 1.52% | 0.48% |
| XGBoost | 5–20% | 204 | 19 | 8.42% | 9.31% |
| XGBoost | 20–50% | 25 | 14 | 29.82% | 56.00% |
| XGBoost | 50–80% | 25 | 23 | 60.70% | 92.00% |
| XGBoost | 80–100% | 34 | 34 | 90.80% | 100.00% |
| TabPFN-2 | 0–5% | 1,597 | 4 | 0.16% | 0.25% |
| TabPFN-2 | 5–20% | 30 | 4 | 9.90% | 13.33% |
| TabPFN-2 | 20–50% | 20 | 5 | 34.17% | 25.00% |
| TabPFN-2 | 50–80% | 3 | 2 | 70.54% | 66.67% |
| TabPFN-2 | 80–100% | 83 | 82 | 97.69% | 98.80% |

XGBoost scored the 50–80% band at an average of about 61%, and 23 of those 25 records departed. TabPFN-2's two largest bands, 0–5% and 80–100%, showed closer agreement in this cohort. Its 50–80% band contained three records, so one outcome changes its observed rate by about 33 percentage points.

Use the raw outputs as churn risk scores. A probability interpretation needs evidence of calibration across score bands on a separate observation cohort. This check assesses the existing scores and gives context to the [threshold sensitivity results](churn-threshold-sensitivity.md).

## Reproduce

Use the main model packages and the checksum-verified TabPFN-2 checkpoint. [Environment and checkpoint setup](../README.md#reproduce-the-main-model-results)

```bash
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/analyze_churn_score_calibration.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt"
```
