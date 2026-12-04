# TabPFN-2 for Churn Without a Recorded Complaint

TabPFN-2 reached **0.782 mean average precision** on the five development folds, up from **0.581** for LightGBM. With 237 selections across the folds, TabPFN-2 found **49 of 50** observed churn cases and LightGBM found **41**. This experiment covers the active segment without a recorded complaint.

## Why test it

LightGBM learns its trees from the available customer records. TabPFN-2 brings a different source of inductive bias. It was pretrained on synthetic classification tasks to predict labels for rows from a new table. At prediction time, the local classifier uses labeled training rows as context to score the unseen rows. This tests whether that prior can improve the ranking with only 50 positive examples in the development cohort. [Hollmann et al., 2025](https://doi.org/10.1038/s41586-024-08328-6)

## Fixed design

- Use the same 1,665 active development records without a complaint, the same five numerical inputs, and the same folds as the LightGBM experiment. Preserve all previous comparator settings. [Boosting comparison](no-complaint-boosting.md)
- Pin Prior Labs' public `tabpfn-v2-classifier-v2_default.ckpt` classifier weights with a SHA-256 check. Use four inference ensemble members, random seed 42, and CPU inference. The larger folds exceed the library's default CPU runtime guard of 1,000 rows. This run allows those folds to run on CPU and uses the original training context without subsampling or fine-tuning. [Prior Labs checkpoint](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/tabpfn-v2-classifier-v2_default.ckpt)
- Evaluate mean outer-fold average precision and cases caught across the previous equal-list sizes. Use the inner folds for threshold selection and the outer folds for measuring actual capture and false alarms. The historical holdout supplies no predictions. [Validation protocol](no-complaint-validation-protocol.md)

### Checkpoint provenance

The classifier checkpoint matches Prior Labs' published SHA-256. The TabPFN-2 paper describes weight training on synthetic tables and separately describes the use of real development datasets to select general settings. Its primary classification benchmark lists OpenML 40701, a 5,000-row churn dataset. This project uses UCI 563, the 3,150-row Iranian Churn dataset. Iranian Churn's inclusion in the separate development-set tuning stage remains unverified. [Published checkpoint](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/tabpfn-v2-classifier-v2_default.ckpt) · [Training method and Extended Data Table 3](https://www.nature.com/articles/s41586-024-08328-6.pdf) · [UCI Iranian Churn](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset)

## Results on the development folds

| Model | Mean AP | Cases caught in 57 selections | In 237 selections | In 385 selections |
| --- | ---: | ---: | ---: | ---: |
| Linear logistic regression | 0.440 | 20 | 30 | 40 |
| XGBoost | 0.478 | 22 | 38 | 45 |
| LightGBM | 0.581 | 26 | 41 | 46 |
| **TabPFN-2** | **0.782** | **35** | **49** | **49** |

Equal-list sizes within each fold come from the piecewise logistic regression at the earlier training-derived cutoffs. They are comparison points for the rankings. TabPFN-2 had the higher AP in all five folds. At 237 selections, it captured at least as many cases in every fold, including three additional cases in fold 4. The inner model selection rule chose TabPFN-2 in all five outer splits.

TabPFN-2 captured all 41 cases found by LightGBM at the middle list size, plus eight others. The sole missed case ranked 80th in fold 1, where the reference list contained 42 records.

| Training recall target | LightGBM caught / false alarms | TabPFN-2 caught / false alarms |
| --- | ---: | ---: |
| 42% | 23 / 15 | 24 / 0 |
| 62% | 34 / 97 | 33 / 11 |
| 82% | 45 / 285 | 40 / 65 |

The middle cutoffs produced similar actual capture and substantially different false-alarm counts. The broadest cutoffs reached different actual recalls because the thresholds were fixed in the inner folds. Equal lists provide a separate view with the number of flags held constant. The 49-of-50 result comes from that equal-list comparison, which directly tests the ordering of the scores.

## Robustness and limits

- Rerunning the outer fits with the validation label column removed from the scorer reproduced the mean AP and equal-list counts. Only the five specified features enter TabPFN's prediction call.
- Removing all 21 records whose five-input profile appeared in multiple folds left 1,644 records and 46 churn cases. TabPFN-2 still led LightGBM in mean AP (0.778 versus 0.568) and in capture at the 221-record comparison point (44 versus 37).
- As a diagnostic, permuting the training labels once per outer fold, using seed `2026 + fold`, reduced the mean AP of TabPFN-2 to 0.039. The observed churn prevalence was 0.030. Validation labels and records were kept fixed in this check.

All these checks reuse a single development cohort from one operator. The AP and captured cases describe this experiment. The selection of the strongest candidate from several previous trials can make development performance optimistic. An evaluation on reserved data with the model and decision rule fixed in advance is the next evidence needed.

## Reproduce

Use the project setup to install the main model packages and download the checkpoint. For the specialist comparison below, also install CatBoost. The evaluation verifies the hash before loading the model. [Main model setup](../README.md#reproduce-the-main-model-results)

```bash
.venv/bin/python -m pip install 'catboost==1.2.10'
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/evaluate_no_complaint_tabpfn.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt"
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/evaluate_no_complaint_tabpfn.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt" --exclude-cross-fold-input-matches
```

On macOS, a compatible OpenMP runtime may need to be on the library search path. The earlier comparison documents the runtime used on this workstation. [OpenMP setup](no-complaint-boosting.md#reproduce)

Built with PriorLabs-TabPFN. [Checkpoint license](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt)
