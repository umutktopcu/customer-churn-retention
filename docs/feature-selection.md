# Choosing Features for Churn Prediction

## Use the information available at scoring time

The prediction target is churn status at the end of month 12. The source describes the inputs as summaries of months 1–9. `Status` defines the recorded active cohort. `Customer Value` has an unspecified formula, and `Charge Amount` includes an undocumented code. `Age Group` represents the same five groups as `Age`, so the model uses one representation. [UCI dataset](https://doi.org/10.24432/C5JW3Z) · [Field audit](data-quality.md#field-definitions-and-treatment)

## How the candidate sets evolved

| Candidate set | Reason to try it | What the comparison supports |
| --- | --- | --- |
| Four source fields | Complaint status describes recorded dissatisfaction. Distinct numbers called and SMS frequency describe usage. Subscription length describes customer tenure. | A compact logistic baseline with distinct business interpretations. On the original development split, it found 75 churn cases versus 66 for the complaint-and-usage rule at the same 185 selections. This comparison measured the baseline as a whole. [Baseline experiment](logistic-regression.md) |
| Six source fields | Add failed calls and total call count. With usage volume held roughly comparable, failures may describe service friction. Total calls measure frequency, while distinct numbers describe the breadth of a customer’s calling pattern. | In the segment without complaints, failed calls raised AP from 0.431 to 0.440 and reduced false alarms from 258 to 239 at 31 captured cases. The all-active models then used the five usage and tenure fields plus complaint status as a common input set. The four- and six-input logistic models tied at 77 captures in the 333-record comparison. [Failed-call experiment](no-complaint-features.md) · [All-active comparison](active-churn-model-comparison.md) |
| Nine source fields | Test call duration, tariff plan, and age group individually and together. Duration describes time spent on calls. Tariff distinguishes prepaid and contractual plans. Age-group indicators allow each group’s association to vary. | Duration improved overall AP in at least four folds for every tested model. Tariff alone made smaller changes. The combined set raised TabPFN-2’s AP from 0.932 to 0.961 and its capture from 82 to 87 at 109 selections. Both TabPFN-2 versions caught 96 cases at 333 selections. [Feature addition experiment](active-churn-feature-additions.md) |

Starting from nine fields and removing each addition in turn supported keeping call duration and age group in the next nonlinear-model comparisons. TabPFN-2 kept the same capture totals without tariff in the main comparison and improved on average precision. Logistic regression benefited from dropping age group at the shorter list size. The value of a field depends on the model and the operating point. [Feature removal and robustness checks](active-churn-feature-additions.md#remove-one-field-at-a-time)

## Call volume and call duration

Churn rates varied across call-duration bands within tenure groups. The [exploratory comparisons](no-complaint-analysis.md#check-the-rebound-by-fold-and-by-exact-tenure) showed a dip and rebound, with sparse counts in several matched subsets. A logistic model can represent a change in slope by adding the amount above a boundary. The two boundaries used here were the median and upper quartile of each model’s training data. The same boundaries were applied to its validation rows.

| Logistic variant in the no-complaint cohort | Mean AP | False alarms at 31 captured cases |
| --- | ---: | ---: |
| Four usage and tenure fields, including failed calls | 0.440 | 239 |
| Add duration as a linear term | 0.441 | 234 |
| Add duration with two changes in slope | 0.449 | 213 |
| Add total calls as a linear term | 0.440 | 243 |
| Add total calls with two changes in slope | 0.451 | 188 |

These early comparisons used pooled development scores to match recall. Matching the starting list size within each fold gave 31 captures for the starting model, 33 for piecewise duration, and 34 for piecewise call count. The piecewise call-count model gained three cases in the first fold and lost one in the third. At the 31-case comparison, it recovered one of the 11 previously missed departures in the duration and tenure group that motivated the experiment.

The later protocol sets cutoffs inside training and measures their behavior in a separate outer fold. EBM also learned a higher-score region at intermediate call counts. [Training-only thresholds](no-complaint-validation-protocol.md) · [EBM feature curves](no-complaint-ebm.md)

## Evidence to use when retaining a feature

1. **Availability.** Check the definition, observation window, and source before measuring predictive value. Apply the same eligibility rule at training and scoring time.
2. **A plausible contribution.** Compare group counts and churn rates, inspect nonlinear patterns, and check overlap with existing inputs. For example, call count and duration are strongly correlated, while duration can still distinguish customers who make similar numbers of calls with different total durations. [Segment exploration](development-segments.md) · [Input correlations](development-associations.md)
3. **Incremental validation.** Add or remove one field from a fixed model and compare on the same folds using AP and matched list sizes. Examine the gains, losses, and stability by fold and subgroup. A combined variant measures the joint effect of its additions. A removal test from that variant answers how much it depends on an individual field.
4. **Independent evaluation.** Learn data-dependent transformations and select features inside training. Freeze the chosen configuration before evaluating it on an independent cohort. Several candidate ideas in this project came from repeated exploration of the same development data, so these results support hypotheses and comparisons within that cohort. [Scikit-learn on feature-selection leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage-during-pre-processing)

## Reproduce

Use the [project setup](../README.md#reproduce) and the relevant comparison report for each experiment. The following checks use the base Python environment.

```bash
.venv/bin/python analysis/evaluate_no_complaint_features.py
.venv/bin/python analysis/profile_no_complaint_patterns.py
.venv/bin/python analysis/evaluate_no_complaint_usage.py
```
