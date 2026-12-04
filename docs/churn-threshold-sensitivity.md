# How Sensitive Are the Churn Cutoffs?

An eight-field TabPFN-2 model ranked the historical departures well, and its cutoff from development identified 16 of 24. The eight-field XGBoost cutoff identified 20. This experiment measures how changes to the cutoff procedure affect the two frozen model specifications. [Historical results](churn-error-analysis.md#frozen-cutoffs-on-the-historical-split)

## Evaluation design

Use 1,733 active development records and 97 observed departures in the same five grouped outer folds. Score the inner folds and choose each model's cutoff for target recall levels of 70%, 75%, 80%, 85%, and 90%. Refit on the full outer training set and apply each cutoff to its outer validation scores. The targets describe how the cutoff is chosen. Validation recall and false alarms measure how it behaves on records left out of that choice.

At the 80% target, repeat cutoff selection after omitting each observed departure from the inner scores, one at a time. Keep the fitted models and outer scores fixed. This shows how much a single positive example can change the decision through cutoff estimation alone. The ranges include the unperturbed outcome and describe this specific omission test.

## Validation outcomes at nearby cutoffs

Each cell shows departures caught out of 97 / false alarms. A false alarm is a flagged record that stayed.

| Training recall target | XGBoost | TabPFN-2 |
| --- | ---: | ---: |
| 70% | 72 / 12 | 73 / 1 |
| 75% | 74 / 21 | 77 / 1 |
| 80% | 78 / 40 | 82 / 1 |
| 85% | 84 / 96 | 83 / 1 |
| 90% | 91 / 200 | 88 / 14 |

![Validation churn capture and false alarms for XGBoost and TabPFN-2 across five training recall targets.](figures/churn-threshold-sensitivity.png)

TabPFN-2 caught six additional departures from the 75% to the 85% target with one false alarm at both points. Its 80% and 85% cutoffs both caught 37 of the 50 departures without a complaint. The one additional departure at 85% had a complaint. XGBoost caught six additional departures without a complaint from 80% to 85%, while its false alarms increased by 56. The separate changes in total capture and in the no-complaint group help explain which cases each threshold adds.

Both models' fold-level validation recall ranged from **73.7% to 94.7%** at the 80% training target. TabPFN-2 produced zero or one false alarm per fold at that target. XGBoost produced three to 17.

## Sensitivity to one omitted departure

Each model had 388 cutoff recomputations, one per departure in each outer training set. For TabPFN-2, the recomputations produced the same validation selections in this specific check. For XGBoost, 48 recomputations changed the selected list across folds 2, 3, and 5.

| XGBoost validation fold | Recomputations with changed lists | Largest change in departures caught | Largest change in false alarms |
| --- | ---: | ---: | ---: |
| 2 | 16 of 78 | 0 | −4 |
| 3 | 16 of 77 | −1 | −2 |
| 5 | 16 of 78 | −2 | −3 |

TabPFN-2's 80% and 85% training targets give two nearby operating points with similar development outcomes. The earlier historical check found that a fixed TabPFN-2 cutoff captured 16 of 24 departures. A later cohort would test whether either neighboring policy transfers across observation periods. [Historical cutoff evaluation](churn-error-analysis.md#frozen-cutoffs-on-the-historical-split)

## Reproduce

Use the main model packages and the checksum-verified TabPFN-2 checkpoint. [Environment and checkpoint setup](../README.md#reproduce-the-main-model-results)

```bash
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/analyze_threshold_sensitivity.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt"
```
