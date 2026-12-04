# Do More Inputs Improve Active Customer Churn Predictions?

Adding call duration, tariff plan, and age group raised TabPFN-2’s mean AP from **0.932 to 0.961**. It captured **87 rather than 82** departures in a 109-record list. At 333 selections both feature sets captured 96 of 97 departures. The tree models gained more at that middle list size.

## Why these three fields

The comparison starts with the same six inputs, 1,733 active development records, and 97 observed churn cases as the model-family experiment. Test one addition at a time, then add all three together. The model settings stay fixed. [Feature selection rationale](feature-selection.md) · [All-active model comparison](active-churn-model-comparison.md)

| Candidate | Why it might add information |
| --- | --- |
| `Seconds of Use` | The existing call count measures how often customers called. The duration measures how much time they spent on calls. Their Spearman correlation is 0.928 in the development cohort, so the experiment tests how much the two fields overlap in prediction. |
| `Tariff Plan` | The source distinguishes pay-as-you-go from contractual plans. There were 93 observed departures among 1,552 pay-as-you-go records and four among 181 contractual records. The raw difference motivates testing the field alongside existing inputs. |
| `Age Group` | Earlier exploration found different churn rates across groups. The experiment uses four indicators with the first age group as the reference. The `Age` field provides a one-to-one encoding of the same groups in this file. |

The six-input set already includes the complaint field. Recorded active status defines this cohort. `Customer Value` has an unspecified formula and `Charge Amount` includes an undocumented code, making these fields lower-priority candidates. [UCI field definitions](https://doi.org/10.24432/C5JW3Z) · [Data quality report](data-quality.md#field-definitions-and-treatment)

## Evaluation

For each outer validation fold, fit logistic regression, Random Forest, XGBoost, LightGBM, and TabPFN-2 with each feature set. Report mean average precision across folds and observed churn captured in equal-size lists. The six-input logistic baseline determines the list sizes on each fold using the cutoffs from the earlier 70%, 80%, and 90% training-recall scenarios. The 333-record comparison also records which cases each feature set gained or lost against the same model using six inputs.

Random Forest keeps the square-root feature sampling rule. With six columns it starts a split search with two sampled candidate features. With the age indicators added, that number becomes three. The nine-source-field variant contains twelve model columns because of the age encoding.

## Mean AP across development folds

| Model | Six inputs | + Duration | + Tariff | + Age group | + All three |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.743 | 0.757 | 0.747 | 0.748 | 0.750 |
| Random Forest | 0.698 | 0.753 | 0.699 | 0.759 | 0.787 |
| XGBoost | 0.815 | 0.845 | 0.816 | 0.843 | 0.862 |
| LightGBM | 0.731 | 0.783 | 0.731 | 0.778 | 0.786 |
| TabPFN-2 | 0.932 | 0.953 | 0.941 | 0.951 | 0.961 |

Duration alone improved overall AP in at least four of five folds for each model. Its contribution was measurable even with the high correlation between duration and call count. Tariff alone produced smaller AP changes. The combined variant improved mean AP for all five models, with the clearest gains in the tree models. On customers without a complaint, the combined variant improved AP for Random Forest (0.440 to 0.575), XGBoost (0.516 to 0.617), LightGBM (0.567 to 0.625), and TabPFN-2 (0.809 to 0.906), while logistic regression declined (0.440 to 0.368).

## Churn captured at equal list sizes

| Model | 109, six inputs | 109, all three added | 333, six inputs | 333, all three added |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 69 | 64 | 77 | 81 |
| Random Forest | 62 | 72 | 85 | 90 |
| XGBoost | 73 | 76 | 88 | 93 |
| LightGBM | 63 | 71 | 84 | 85 |
| TabPFN-2 | 82 | 87 | 96 | 96 |

With 109 selections, duration and age group each increased TabPFN-2’s capture from 82 to 86, and tariff alone increased it to 83. At the same list size, LightGBM caught 72 with duration alone and 71 with all three fields. With 333 selections, the expanded XGBoost gained five cases and retained every case found by its six-input version. Compare TabPFN-2’s two middle lists by record: the expanded version gained one case and dropped one, for a total of 96 with each set. Both versions captured all 97 departures at 559 selections.

These are exploratory comparisons on the same development folds used in the earlier model study. They estimate how each feature set behaves under the fixed model configurations in this cohort. The reserved test records received no predictions in this experiment.

## Remove one field at a time

Adding a field to the six-input baseline measures its value given those six fields. To see how much each field contributes alongside the other two additions, start with nine and refit each model after removing duration, tariff, or all four age-group indicators. Use the same folds, model settings, and list sizes as the addition experiment. With the age indicators removed, the Random Forest's square-root rule samples two candidate columns per split instead of three.

Measure overall and no-complaint AP, then compare which departures each version finds at the same list size. At a fixed size, one additional departure found means one fewer false alarm. Track gained and lost cases so an unchanged total can be checked for changes in who was flagged.

| Model | Nine fields, AP | Without duration | Without tariff | Without age group |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.750 | 0.748 | 0.749 | 0.760 |
| Random Forest | 0.787 | 0.755 | 0.802 | 0.714 |
| XGBoost | 0.862 | 0.845 | 0.862 | 0.845 |
| LightGBM | 0.786 | 0.778 | 0.786 | 0.783 |
| TabPFN-2 | 0.961 | 0.959 | 0.967 | 0.948 |

Churn cases captured at 109 and 333 selections, respectively.

| Model | Nine fields | Without duration | Without tariff | Without age group |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 64 / 81 | 63 / 81 | 64 / 81 | 69 / 77 |
| Random Forest | 72 / 90 | 69 / 87 | 72 / 90 | 64 / 83 |
| XGBoost | 76 / 93 | 76 / 88 | 76 / 93 | 74 / 91 |
| LightGBM | 71 / 85 | 69 / 87 | 71 / 85 | 72 / 86 |
| TabPFN-2 | 87 / 96 | 86 / 96 | 87 / 96 | 86 / 96 |

- **Call duration.** Removing it lowered XGBoost AP in four folds and lost five cases at 333 selections, all without a recorded complaint. TabPFN-2 retained all 96 of its cases at 333, while its AP within the no-complaint group fell from 0.906 to 0.879. Duration's value depends on the model and on which part of the ranking is evaluated.
- **Tariff plan.** Removing it improved TabPFN-2 AP in four folds and tied in one. At 109 selections the model still caught 87 cases, gaining two and losing two. At 333 it kept the same 96 cases. XGBoost and LightGBM had unchanged AP in all five folds and captured the same churn cases at 109 and 333. This supports evaluating a model with fewer inputs.
- **Age group.** Removing it lowered AP in all five folds for XGBoost and Random Forest, and in four for TabPFN-2. Logistic regression caught five more departures at 109 selections and four fewer at 333. The age group's association with churn varies across the ranking and across model families.

Holding the Random Forest's candidate count at three per split reduced the apparent effect of dropping age group. AP went from 0.787 to 0.767 and short-list capture went from 72 to 70. With the original square-root rule, the same removal reduced AP to 0.714 and short-list capture to 64. Both results favor keeping age group in this forest, and the size of the gain depends on the feature sampling rule. To reproduce the check, set `max_features=3` in [the Random Forest builder](../analysis/evaluate_no_complaint_model_families.py) and rerun the ablation.

### Check for matching inputs across folds

The nine-input set has two records whose encoded inputs match a record in a different fold. Removing a field increases that count to 10 without duration, six without tariff, and nine without age group. Exclude the union of these records from every variant so the models still train and validate on the same rows. This drops 21 records, including four departures, leaving 1,712 records with 93 departures. Recalculating the logistic reference cutoffs on this subset gives equal lists of 104, 347, and 549 records.

Without tariff, TabPFN-2's AP rose from 0.963 to 0.966 and its 104-record list still caught 83 cases. At 347 selections it caught 93 instead of 92. XGBoost without duration caught 84 instead of 90 at that list size, and TabPFN-2 without age group fell to 0.947 AP. The direction of these three comparisons held on the subset. This check uses the same development population and supports carrying the tariff-free, eight-field set forward as a candidate for independent evaluation.

## Reproduce

Install the main model packages and download the checkpoint. Then run the comparison from the repository root. [Environment and checkpoint setup](../README.md#reproduce-the-main-model-results)

```bash
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/evaluate_active_feature_additions.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt"
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/evaluate_active_feature_additions.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt" --ablation
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/evaluate_active_feature_additions.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt" --ablation --exclude-cross-fold-input-matches
```
