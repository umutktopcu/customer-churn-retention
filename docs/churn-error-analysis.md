# Which Churn Cases Do the Models Miss?

This audit uses the frozen eight-field XGBoost and TabPFN-2 candidates. The inputs, model settings, and checkpoint come from the [feature removal experiment](active-churn-feature-additions.md#remove-one-field-at-a-time). Each development record receives one score from a model trained on the other four grouped folds. Compare the models at the 78-case point identified by the [workload analysis](churn-workload.md#workload-at-a-common-recall-target).

## Paired errors at 78 departures caught

| Observed departures | Both found | XGBoost only | TabPFN-2 only | Both missed |
| --- | ---: | ---: | ---: | ---: |
| No recorded complaint (50) | 28 | 3 | 6 | 13 |
| Recorded complaint (47) | 44 | 3 | 0 | 0 |
| **All (97)** | **72** | **6** | **6** | **13** |

TabPFN-2 found 34 of 50 departures without a complaint. XGBoost found 31. All six departures uniquely identified by TabPFN-2 had no recorded complaint. XGBoost uniquely identified three with a complaint and three without one. The models also agreed on one false alarm, which had a recorded complaint. XGBoost had 29 additional false alarms, all among records without a complaint.

### Check where the differences recur

Use the tenure and call-duration bands from the [earlier exploration](no-complaint-analysis.md#call-duration-has-a-dip-and-rebound-within-tenure-bands). Five of TabPFN-2's six unique captures came from customers with up to 32 months of tenure and up to 2,493 seconds of calls. The five cases fell across folds 1, 3, and 5. In the previously investigated group with 33–38 months of tenure and 4,084–7,141 seconds of calls, each model found nine of 13 departures and they shared eight of those captures.

The clearest concentration of shared misses was among 125 records without a complaint, with 33–38 months of tenure and up to 2,493 seconds of calls. Both models missed all five departures in this band, spread across four validation folds. The band accounts for five of the 13 shared misses, while its observed churn rate was 4%. Use this band to investigate errors and retain the small case count when interpreting the pattern.

TabPFN-2 had higher AP in every fold, both overall and among records without a complaint. For the latter group its AP ranged from 0.780 to 1.000, while XGBoost ranged from 0.270 to 0.799. At the pooled 78-case cutoffs, both found only two of the seven departures without a complaint in fold 4. Higher average precision can coexist with shared misses at a particular cutoff.

Six development records shared their eight-field inputs with a different fold. They had zero observed departures. After excluding those records and retraining both candidates, TabPFN-2 still flagged 79 records to catch 78 departures. XGBoost flagged 114. Mean AP on this subset was 0.967 and 0.858, respectively.

## Training-label negative control

Keep the same development folds, eight input fields, and model settings for both candidates. Pass only the selected validation features to the scorer. Then independently permute the training labels inside each fold for three runs using seeds 2026, 2027, and 2028. Each permutation keeps the number of departures in the training fold and changes which training record receives each label. Score the same validation rows and evaluate against their original outcomes. The earlier [TabPFN-2 check](no-complaint-tabpfn.md#robustness-and-limits) used one permutation and focused on customers without a complaint.

| Training labels | XGBoost mean AP | TabPFN-2 mean AP | XGBoost without complaint | TabPFN-2 without complaint |
| --- | ---: | ---: | ---: | ---: |
| Observed | 0.862 | 0.967 | 0.617 | 0.911 |
| Permuted, seed 2026 | 0.078 | 0.061 | 0.051 | 0.024 |
| Permuted, seed 2027 | 0.068 | 0.071 | 0.039 | 0.064 |
| Permuted, seed 2028 | 0.068 | 0.061 | 0.048 | 0.035 |

Both models' validation AP fell toward the observed churn prevalence of 0.056. In the subset without a complaint, observed churn prevalence was 0.030 and AP also fell sharply in all three runs. The control shows that the high validation AP depends on the observed pairing of training features and labels in this evaluation. The [checkpoint provenance](no-complaint-tabpfn.md#checkpoint-provenance) and [scoring-window audit](#confirm-the-scoring-window) document separate evidence about weight training and data availability.

## Frozen cutoffs on the historical split

The [original holdout](holdout-evaluation.md) has already been used in this project. Removing exact duplicate rows within that split leaves 433 records with 24 departures. The eight-field profiles of these records are distinct from the prepared development profiles. Select each cutoff using the 80% capture target on out-of-fold development scores, refit on all prepared development records, and apply those cutoffs directly to the historical scores.

| Candidate | AP | Flagged | Caught of 24 | Missed | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.886 | 30 | 20 | 4 | 10 |
| TabPFN-2 | 0.981 | 16 | 16 | 8 | 0 |

TabPFN-2 ranked departures higher overall, and its frozen cutoff flagged fewer records and caught fewer departures. Both caught eight of the 14 departures without a complaint, and XGBoost found two additional departures in that group.

The two resulting list sizes provide a paired check of the rankings. At **16 selections**, both models caught all 16 cases in their respective lists. At **30 selections**, TabPFN-2 caught all 24 observed departures and XGBoost caught 20. Flagging 30 records illustrates the ranking on this split. The frozen TabPFN-2 cutoff still caught 16. Each departure contributes about 4.2 percentage points of recall, given the 24 cases.

## Confirm the scoring window

UCI describes the inputs as summaries from the first nine months and the churn label as the customer's state at the end of month 12. The CSV supplies no customer identifier or event timestamps. Recorded `Status` defines the active cohort, and its precise measurement date and operational criteria remain unspecified. A prospective evaluation would need to verify eligibility at the scoring date and apply equivalent definitions of complaints, tenure, age group, and usage over the observation window. [UCI dataset](https://doi.org/10.24432/C5JW3Z) · [Field audit](data-quality.md#field-definitions-and-treatment)

The published UCI release describes one operator and one observation period. We found no compatible public cohort from a later reporting period. A separate Bulgarian release describes business accounts using subscriber totals and revenues, so it would require a separate model comparison with aligned outcomes and predictors. [UCI dataset](https://doi.org/10.24432/C5JW3Z) · [Bulgarian telecom dataset](https://doi.org/10.17632/nrb55gr66h.1)

## Reproduce

Use the main model packages and the verified TabPFN-2 checkpoint. [Environment and checkpoint setup](../README.md#reproduce-the-main-model-results)

```bash
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/analyze_churn_errors.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt"
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/check_churn_label_control.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt"
```
