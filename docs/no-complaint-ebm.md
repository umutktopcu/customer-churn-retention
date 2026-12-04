# Explaining Churn Risk with an Additive Model

The Explainable Boosting Machine (EBM) captured **44 of 50** observed churn cases at the 237-record comparison point. Piecewise logistic regression captured **33**, LightGBM **41**, and TabPFN-2 **49**. The additive model also learned a higher-risk band at intermediate call counts. The cohort covers active customers without a recorded complaint.

## Model and evaluation

EBM learns a separate contribution to the churn score for each input. Logistic regression uses a straight line for each input unless nonlinear terms are specified. EBM uses small trees to learn a step function for each input and adds the contributions on the log-odds scale. [Explainable Boosting Machine](https://interpret.ml/docs/ebm.html)

The experiment uses the same 1,665 development records, 50 churn cases, five numeric inputs, and grouped folds used in the earlier comparisons. A fixed configuration uses main effects, up to 24 quantile bins per input, two-leaf trees, a minimum leaf size of 4% of each training split, and 600 cyclic boosting rounds at a learning rate of 0.02. Inner folds set cutoffs. Outer folds measure outcomes at those cutoffs. [Validation protocol](no-complaint-validation-protocol.md)

| Model | Mean outer AP | 57 selections | 237 selections | 385 selections |
| --- | ---: | ---: | ---: | ---: |
| Linear logistic regression | 0.440 | 20 | 30 | 40 |
| Piecewise logistic regression | 0.451 | 20 | 33 | 41 |
| **Additive EBM** | **0.576** | **27** | **44** | **48** |
| LightGBM, earlier run | 0.581 | 26 | 41 | 46 |
| TabPFN-2, earlier run | 0.782 | 35 | 49 | 49 |

Equal list sizes come from the piecewise logistic model’s training-derived cutoffs and sum across folds. EBM improved on the piecewise model in AP on all five outer folds. At cutoffs set for 62% recall in training, EBM caught 30 cases with 62 false alarms. Piecewise logistic regression caught 33 with 204 false alarms. The equal-list and cutoff results measure different trade-offs. [Boosting comparison](no-complaint-boosting.md) · [TabPFN-2 comparison](no-complaint-tabpfn.md)

## Shape and data support

![Five feature contributions with ranges across development fits and counts in each input interval.](figures/no-complaint-ebm-effects.png)

Each curve shows how a feature changes the fitted log-odds relative to its median with the other terms held fixed. The shading gives the range across five fits, which use overlapping training data. The lower panels show how many development records support each part of the curve.

**Total calls.** All five fits put the contribution at 95 calls above the median value of 74 calls. The median difference is +2.75 log-odds at 95 calls and −0.34 at 112 calls. In the raw cohort, 19 of 409 records with 75–112 calls churned, compared with 2 of 423 with 41–74 calls and 0 of 415 with more than 112 calls. The rise in the middle is visible in this cohort. A specific score jump, such as the one near 100 calls, depends on the fitted bins and the sample.

**Failed calls.** Moving from 2 to 12 failed calls raised the score contribution in all five fits. The raw churn rates by failed-call count were 3.1% (0–2), 3.4% (3–7), 3.5% (8–12), and 2.0% (13+). Total call volumes differ across these bands. Within the 75–112 total-call band, there were 0 churn cases in 77 records with 0–2 failed calls and 8 in 101 records with 8–12. The 13+ failed-call band overall also contains 200 records with more than 112 total calls, among whom no churn was observed. These are conditional associations within the available sample, and counts are small in several groups.

These curves and scores describe the same development cohort used in earlier experiments. The chart range describes variation across fits. Each observed rate describes an aggregate group. The previously inspected holdout receives no EBM predictions in this experiment.

## Reproduce

Use the project data and environment setup, then install the optional InterpretML core package. [Project setup](../README.md#reproduce)

```bash
.venv/bin/python -m pip install 'interpret-core==0.7.8'
.venv/bin/python analysis/evaluate_no_complaint_ebm.py
```
