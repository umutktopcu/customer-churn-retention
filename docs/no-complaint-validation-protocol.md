# Training-Only Model and Threshold Selection

The previous churn comparisons used validation outcomes to find the smallest list that captured a given number of churn cases. That describes the ranking on those outcomes. This experiment tests what happens when the model and risk threshold are selected inside training and then applied to the outer validation fold.

## Procedure

The prepared cohort has 1,665 active records without a complaint and 50 observed churn cases. Freeze the two [existing logistic candidates](feature-selection.md#call-volume-and-call-duration) before running this comparison. Both use the same five raw inputs and L2 penalty. One treats call frequency as linear, and the other adds the two piecewise terms. Evaluate the two fixed candidates and the policy that chooses between them.

In each of the five outer folds:

1. Put one existing fold aside. Use the other four folds for inner validation, rotating which of those four is scored and fitting on the remaining three. Learn scaling and piecewise boundaries in each fit.
2. Choose the candidate with the highest mean inner average precision (AP). Resolve exact ties in favor of the linear candidate. Use inner validation scores and outcomes to pick a separate score cutoff for each candidate and recall scenario.
3. Fit each candidate on all four outer training folds. Apply its frozen cutoffs to the fifth fold. Record ranking AP, missed churn cases, and false alarms on that fold. The selection policy uses the scores and cutoffs of the candidate chosen in step 2.

The training recall scenarios of 42%, 62%, and 82% correspond to the previous comparisons at 21, 31, and 41 of 50 churn cases. They illustrate different recall goals. Outer recall and list size are measured outcomes of the training procedure.

## Results

Mean outer AP was **0.440** for linear logistic regression, **0.451** for piecewise logistic regression, and **0.449** for the selection policy. Inner validation chose piecewise in four folds and linear in fold 2. The mean AP values for the two fixed candidates reproduce the previous rankings because their outer training sets are the same.

| Target recall in training | Model or policy | Churn caught out of 50 outside training | False alarms outside training |
| --- | --- | ---: | ---: |
| 42% | Linear | 19 | 25 |
| 42% | Piecewise | 20 | 37 |
| 42% | Inner selection | 20 | 26 |
| 62% | Linear | 32 | 239 |
| 62% | Piecewise | 33 | 204 |
| 62% | Inner selection | 33 | 212 |
| 82% | Linear | 40 | 426 |
| 82% | Piecewise | 41 | 344 |
| 82% | Inner selection | 40 | 358 |

At the 62% training target, the piecewise model caught one more churn case and flagged 35 fewer records that stayed than the linear model. That aggregate combines different outcomes by fold. It gained three churn cases in fold 1 and lost two in fold 3. At the 42% target, it found one additional churn case with 12 additional false alarms. The trade-off varies by target.

## Interpretation

The nested design controls which rows inform model and threshold selection in each run. The two candidate designs still came from prior exploration of these same 50 churn cases. This is an internal check with stricter evaluation, with the original published holdout serving as a historical comparison. An independent cohort is needed to assess the selected model and threshold on genuinely new outcomes.

The follow-up applies this protocol to Random Forest, XGBoost, and RBF SVM alongside the two logistic candidates. [Model family comparison](no-complaint-model-families.md)

## Reproduce

Use the [data and environment setup](../README.md#reproduce), then run:

```bash
.venv/bin/python analysis/evaluate_no_complaint_protocol.py
```
