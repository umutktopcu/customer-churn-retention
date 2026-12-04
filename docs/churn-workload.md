# Churn Capture, Workload, and Scoring Time

Score every active record and measure how many records each model must flag to reach a given churn capture. This comparison uses XGBoost and TabPFN-2 with the same eight- and nine-field variants from the feature removal experiment. The eight-field variant leaves out tariff plan. [Feature removal experiment](active-churn-feature-additions.md#remove-one-field-at-a-time)

To capture **78 observed departures**, TabPFN-2 flagged **79 records** and XGBoost flagged **108** in the pooled development comparison. On a 347-record batch, median scoring time was **3.80 seconds** for eight-field TabPFN-2 and **0.52 milliseconds** for eight-field XGBoost on the same CPU workstation.

## Evaluation design

Use the same five grouped development folds, with 1,733 active records and 97 observed departures. Both algorithms retain their previous settings. Each record receives one outer-fold score from each candidate. Compare workload at 70%, 80%, and 90% recall, corresponding to at least 68, 78, and 88 of the 97 departures.

The analysis answers two questions.

1. **What does each ranking achieve on these records?** Choose the smallest score-threshold list that reaches each capture target on the pooled outer scores. Tied scores enter together. The targets use the observed validation outcomes to describe the rankings.
2. **How does a cutoff selected before validation behave?** Within each outer training set, score the inner validation folds and set a separate cutoff for each model and target. Refit on the outer training set and apply its cutoff on the outer validation fold. Report the realized recall, workload, and false alarms. A training recall target produces a range of realized recall and workload across folds.

## Workload at a common recall target

Each cell reports observed departures caught / records flagged. A score tie at the cutoff can put a model one case above the minimum target at the reported points.

| Target recall | XGBoost, 8 fields | XGBoost, 9 fields | TabPFN-2, 8 fields | TabPFN-2, 9 fields |
| --- | ---: | ---: | ---: | ---: |
| At least 70% | 69 / 78 | 69 / 78 | 68 / 69 | 68 / 69 |
| At least 80% | 78 / 108 | 78 / 108 | 78 / 79 | 78 / 79 |
| At least 90% | 89 / 263 | 89 / 263 | 88 / 102 | 88 / 102 |

At the 78-case point, TabPFN-2 had one false alarm and XGBoost had 30. The 90% row compares lists that clear a common minimum recall, and XGBoost caught one additional departure at its cutoff. Each model captured and flagged the same counts with eight and nine fields at all three targets.

## Results at cutoffs learned inside training

Each cell reports observed departures caught / records flagged, using each fold's cutoff as selected inside its training set.

| Training recall target | XGBoost, 8 fields | XGBoost, 9 fields | TabPFN-2, 8 fields | TabPFN-2, 9 fields |
| --- | ---: | ---: | ---: | ---: |
| 70% | 72 / 84 | 72 / 84 | 73 / 74 | 73 / 74 |
| 80% | 78 / 118 | 78 / 118 | 82 / 83 | 78 / 79 |
| 90% | 91 / 291 | 91 / 291 | 88 / 102 | 88 / 103 |

At the 80% training target, the eight-field TabPFN-2 caught 82 of 97 departures (84.5%), including 37 of 50 without a complaint. Eight-field XGBoost caught 78 (80.4%), including 31 without a complaint. TabPFN-2 flagged fewer records in each of the five folds. The observed recall levels differ, so the pooled 78-case comparison provides the direct workload comparison at equal capture. The two TabPFN-2 variants also reached different observed recall at the 80% training target despite tying in pooled workload at that target.

## Local CPU timing

Each candidate scores the same validation batch in each fold. Measure fit separately, time three calls after the first prediction, and take the median of the five folds' median warm scoring times. The median batch size is 347 records. The arm64 macOS run uses one XGBoost thread and four PyTorch CPU threads.

| Candidate | Median fit, ms | Median warm batch score, ms |
| --- | ---: | ---: |
| XGBoost, 8 fields | 9 | 0.519 |
| XGBoost, 9 fields | 9 | 0.533 |
| TabPFN-2, 8 fields | 30 | 3,797.104 |
| TabPFN-2, 9 fields | 32 | 4,135.608 |

These are local elapsed times for an in-memory batch in the tested configuration. Deployment throughput also depends on batch size, feature retrieval, runtime settings, and hardware.

## Interpreting the cost trade-off

At a matched capture count, every avoided selection removes one false alarm. At the 78-case point, the estimated difference in contact spending is 29 times the average cost per attempted contact. Compare that amount with the difference in scoring and operating costs. The eight-field variants are candidates for independent validation, with TabPFN-2 offering lower observed outreach workload and XGBoost offering faster scoring. These estimates use development data from one operator. To estimate incremental retention value, measure how often an offer changes the outcome using a randomized pilot. [Pilot design](retention-scenarios.md#measure-the-effect-of-an-offer)

## Reproduce

Use the main model packages and the checksum-verified TabPFN-2 checkpoint. [Environment and checkpoint setup](../README.md#reproduce-the-main-model-results)

```bash
HF_HUB_OFFLINE=1 SKB_DATA_DIRECTORY="$tabpfn_checkpoint_dir/skrub" \
  .venv/bin/python analysis/evaluate_churn_workload.py \
  "$tabpfn_checkpoint_dir/tabpfn-v2-classifier-v2_default.ckpt"
```
