# Which Inputs Help Predict Churn Without a Complaint?

Adding **failed call count** reduced false alarms from **258 to 239** at the same 31 churn cases and improved mean average precision from **0.431 to 0.440**. Age group reduced false alarms in broader lists and lowered the quality of the full ranking. These results show how the choice of inputs depends on which part of the ranking matters.

## Start with the errors

At the general model's 80% overall recall comparison, both the general and specialist models were allowed to flag the same 290 customers without a complaint. Both missed **18** churn cases and both flagged **246** customers who stayed. The table summarizes those two error groups.

| Median | Missed churn, 18 records | False alarms, 246 records |
| --- | ---: | ---: |
| Reported calls | 93.5 | 28.5 |
| Seconds of use | 5,558 | 1,935 |
| Failed calls | 11.5 | 2 |
| Subscription months | 35.5 | 27 |

Many of the missed cases were still using the service. Failed calls and reported calls are positively associated (Spearman **0.540**), so the error profiles alone cannot separate service problems from usage volume. In the middle third of call frequency (52–94 calls), churn appeared in 14 of 476 records with a failed call and zero of 78 records without one. The lower third shows a different direction (18 of 364 versus 12 of 200). These descriptive comparisons motivate a test of failed calls alongside usage.

## Review the full field set

The prepared segment contains 1,665 active records without a complaint and 50 observed churn cases. The table accounts for all original fields. Spearman correlations describe associations with `Churn` within this segment.

| Field | Spearman with churn | Role in the experiment |
| --- | ---: | --- |
| Distinct Called Numbers | −0.173 | Starting input. Test its removal. |
| Subscription Length | −0.117 | Starting input. Test its removal. |
| Frequency of SMS | −0.142 | Starting input. Test its removal. |
| Frequency of use | −0.122 | Test as an addition. Correlation with call duration is 0.926. |
| Seconds of Use | −0.128 | Test as a separate addition. |
| Call Failure | −0.038 | Test the raw failed call count. A failure rate requires the source event definitions. |
| Tariff Plan | −0.058 | Test the binary plan code. All 50 churn cases were among 1,500 prepaid records. The 165 contractual records had zero observed churn cases. |
| Age Group | −0.058 | Test age categories with indicator columns. Group 2 had 27 churn cases in 523 records. Group 3 had 19 in 753. |
| Age | −0.058 | Same five groups as `Age Group`. Use one representation. |
| Charge Amount | −0.048 | Descriptive check. Five records use the undocumented code `10`. |
| Customer Value | −0.161 | Descriptive check. Correlation with SMS frequency is 0.818. Confirm how and when the value is calculated before model use. |
| Complains | Constant | Defines membership of the segment. |
| Status | Constant | Defines the active cohort used by the project. |
| Churn | Outcome | Observed label for training and evaluation. |

## Compare one change at a time

All nine variants use the same training and validation rows, logistic regression settings, and training-only scaling as the [specialist model](no-complaint-model.md). Eight variants each remove or add one source input. Age group is encoded as four indicators, with group 1 as the reference. The candidate inputs stay the same across all five folds.

Average precision (AP) describes the full validation ranking and is averaged across folds. The false alarm counts use the smallest list at each matched recall on the pooled validation scores. The targets 21, 31, and 41 come from the general model's earlier threshold comparisons. The numbers describe development results and do not establish operating thresholds for new customers.

| Change from starting model | Mean AP | False alarms at 21 cases | At 31 cases | At 41 cases |
| --- | ---: | ---: | ---: | ---: |
| Starting three inputs | 0.431 | 37 | 258 | 531 |
| Remove distinct called numbers | 0.409 | 33 | 474 | 724 |
| Remove subscription length | 0.177 | 96 | 253 | 456 |
| Remove SMS frequency | 0.295 | 66 | 339 | 737 |
| Add call frequency | 0.427 | 34 | 225 | 512 |
| Add call duration | 0.428 | 34 | 248 | 511 |
| Add tariff plan | 0.432 | 34 | 256 | 518 |
| **Add failed call count** | **0.440** | **25** | **239** | **391** |
| Add age group | 0.355 | 59 | 209 | 324 |

- **Subscription length** has the largest effect on full-ranking AP. Removing it does improve the 41-case list. The best-performing inputs can depend on how far down the ranking the search extends.
- **Tariff plan** showed a strong raw difference between categories. Adding it to the existing inputs raised AP by 0.001 and produced two fewer false alarms in the 31-case list.
- **Failed call count** is the strongest candidate for a follow-up. It reduced false alarms at all three points and raised AP in four of five folds. The gains were concentrated in folds 1 and 3, while fold 5 declined from 0.451 to 0.394.
- **Age group** is a candidate for broader lists. It had 49 fewer false alarms at 31 cases and 207 fewer at 41, while AP dropped from 0.431 to 0.355 and the 21-case list produced more false alarms.

## Check rankings within each fold

The pooled threshold comparison can shift selections between folds. As a cross-check, give each variant exactly the number of selections the starting model made in each fold and compare the total churn cases found. This tests rankings within folds at the same list sizes.

| Model | 58 records selected | 289 selected | 572 selected |
| --- | ---: | ---: | ---: |
| Starting three inputs | 21 | 31 | 41 |
| Add failed call count | 22 | 32 | 45 |
| Add age group | 18 | 35 | 45 |

The pattern also appears within folds. Age group performs worse in the shortest list and better in the broader lists. The failed-call candidate improves all three comparisons. With 50 observed churn cases, each case changes segment recall by two percentage points. The follow-up should test whether failed calls add value at comparable usage levels and whether the selected changes hold in new evaluation data.

## Reproduce

Use the [data and environment setup](../README.md#reproduce), then run:

```bash
.venv/bin/python analysis/evaluate_no_complaint_features.py
```
