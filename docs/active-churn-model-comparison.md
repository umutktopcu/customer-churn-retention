# Churn Risk Across Active Telecom Customers

With 333 selections across the development folds, **TabPFN-2 captured 96 of 97** observed departures. XGBoost captured **88**, Random Forest **85**, LightGBM **84**, and six-input logistic regression **77**. This is an equal-list comparison on the prepared active cohort.

## Cohort and comparison

The prepared development data contains 1,733 active records and 97 observed departures. The 68 records with a complaint account for 47 departures. The 1,665 records without a complaint account for the other 50. This experiment scores both groups together and checks their capture separately. The earlier specialist experiment scored the records without a complaint. [Data preparation](data-quality.md#prepared-data-for-subsequent-experiments) · [No-complaint experiment](no-complaint-tabpfn.md)

| Model | Role in the comparison |
| --- | --- |
| Logistic regression, four inputs | Refit the original model specification on the prepared development folds. |
| Logistic regression, six inputs | Measure how far a linear baseline can go with the expanded feature set. |
| Random Forest | Test bagging with the earlier configuration of 200 shallow trees. |
| XGBoost | Test sequential boosting with the earlier 120 depth-two tree configuration. |
| LightGBM | Test the earlier leaf-wise boosting configuration with a four-leaf limit. |
| TabPFN-2 | Test the fixed pretrained classifier with four inference ensemble members. |

The six-input comparison uses distinct numbers called, subscription length, SMS count, failed calls, total calls, and complaint status for every model. Active status defines the population. Model settings are carried forward from the earlier experiments. [Model-family settings](no-complaint-model-families.md) · [LightGBM settings](no-complaint-boosting.md) · [TabPFN checkpoint](no-complaint-tabpfn.md)

The five outer development folds use the existing profile groups. In each outer training set, inner validation estimates each model’s cutoffs for 70%, 80%, and 90% training recall. For the equal-list comparison, the six-input logistic model’s cutoff determines a list size from the outer scores in each fold. Each candidate receives that many places in the same fold. The sizes illustrate the ranking at several points. Mean AP is computed within each outer fold and averaged across the five folds.

## Results by complaint status

| Model | Overall AP | AP without complaint | Caught at 109 | Caught at 333 | Caught at 559 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression, four inputs | 0.747 | 0.433 | 68 | 77 | 85 |
| Logistic regression, six inputs | 0.743 | 0.440 | 69 | 77 | 88 |
| Random Forest | 0.698 | 0.440 | 62 | 85 | 93 |
| XGBoost | 0.815 | 0.516 | 73 | 88 | 93 |
| LightGBM | 0.731 | 0.567 | 63 | 84 | 87 |
| **TabPFN-2** | **0.932** | **0.809** | **82** | **96** | **97** |

| Model | With complaint, out of 47 | Without complaint, out of 50 | Caught / false alarms at the cutoff set for 80% recall in training |
| --- | ---: | ---: | ---: |
| Logistic regression, four inputs | 47 | 30 | 78 / 270 |
| Logistic regression, six inputs | 47 | 30 | 77 / 256 |
| Random Forest | 46 | 39 | 79 / 190 |
| XGBoost | 47 | 41 | 77 / 101 |
| LightGBM | 43 | 41 | 77 / 197 |
| **TabPFN-2** | **47** | **49** | **79 / 10** |

The two complaint columns above use 333 selections for each model. In that comparison, TabPFN-2 captured nine departures without a complaint that XGBoost missed. XGBoost captured one that TabPFN-2 missed. Both captured all 47 departures with a complaint. The last column applies each candidate’s training-derived cutoff, so each model can flag a different number of records. For example, TabPFN-2 and Random Forest both caught 79 departures at those cutoffs, with 10 and 190 false alarms, respectively.

## What the comparison explains

XGBoost led the tree models in overall AP. LightGBM led them within the group without a complaint. The fixed LightGBM configuration used a minimum of 56 records per leaf in each outer training set. In three of five splits the training set had only 48–54 complaint records, and the fitted trees used zero splits on the complaint feature. In the other two splits, each had 58 complaint records and the trees used that feature. This connects the observed overall ranking with a specific configuration and subgroup size.

An additional run removed the 21 records whose six model inputs matched records in another fold, including four churn cases. On the remaining 1,712 records and 93 departures, TabPFN-2 led on mean AP (0.937 versus 0.819 for XGBoost). At the middle equal-list comparison of 347 selections, it captured 92 departures. XGBoost caught 86, while Random Forest and LightGBM each caught 82. This check uses a subset of the same development cohort.

The 80% training recall scenario illustrates how the cutoffs behaved on validation. These cutoffs and list sizes are diagnostic points on one development cohort, with 97 observed departures. The reserved test split received no predictions in this experiment. Earlier holdout results cover a different stage of the project.

## Reproduce

Install the main model packages and download the checkpoint using the project setup. From the repository root, run the all-active script with the local checkpoint file. It verifies the checkpoint hash. [Environment and checkpoint setup](../README.md#reproduce-the-main-model-results)

```bash
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/evaluate_active_churn_models.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt"
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/evaluate_active_churn_models.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt" --exclude-cross-fold-input-matches
```
