# Comparing XGBoost, LightGBM, and CatBoost for Churn

LightGBM reached **0.581 mean average precision** across five development folds. At an equal list size of 237 records, it captured **41 of 50** observed churn cases, compared with **38** for XGBoost and **30** for linear logistic regression. The cohort contains active customers without a recorded complaint.

## What the papers suggest testing

- **XGBoost** uses gradient and curvature information from the loss to score splits and estimate leaf updates. It regularizes tree complexity and shrinks updates. The original system also improved training efficiency through methods for sparse inputs and approximate split search. Our existing configuration uses shallow trees and small updates. [Chen and Guestrin, 2016](https://arxiv.org/abs/1603.02754)
- **LightGBM** was developed to make split search cheaper at scale. Its original paper introduced gradient-based one-side sampling and bundling of mutually exclusive features. Its leaf-wise growth also offers a different way to spend a small tree's split budget. The comparison here uses standard gradient boosting and tests that growth strategy with a cap on size. [Ke et al., 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) · [LightGBM tree growth](https://lightgbm.readthedocs.io/en/stable/Features.html#leaf-wise-best-first-tree-growth)
- **CatBoost** introduced ordered boosting to reduce prediction shift from computing training updates on predictions already influenced by the same labels. In the ordered scheme, the prediction for a training row is based on earlier rows in a permutation. The package also introduced a categorical encoding method. With the same five numerical inputs, compare Plain and Ordered under identical settings to test the boosting change in isolation. [Prokhorenkova et al., 2018](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)

An Iranian Churn study removed 300 exact repeats and reported CatBoost as its best tuned model. Another comparison reported PR-AUC of 0.952 for XGBoost, 0.958 for LightGBM, and 0.957 for CatBoost on the full Iranian data, including `Status` as a predictor. Their populations and evaluation protocols differ from our active no-complaint segment. These studies motivate candidates rather than supply comparable reference scores. [Yuan and Liu, 2025](https://doi.org/10.1145/3757110.3757152) · [Cross-sector benchmark, Table 4](https://www.mdpi.com/2078-2489/17/9/880)

## Fixed trial design

Reuse the five raw features, the prepared cohort with 1,665 records and 50 churn cases, and the [training-only protocol](no-complaint-validation-protocol.md). Keep the logistic, XGBoost and RBF-SVM settings from the [previous comparison](no-complaint-model-families.md). Set the new configurations before scoring:

| Candidate | Fixed settings and rationale |
| --- | --- |
| LightGBM | 120 trees, learning rate 0.05, at most four leaves and depth three, minimum leaf size set to 4% of that training set, L2 leaf penalty 5. Up to four leaves matches the depth-two XGBoost leaf budget while allowing asymmetric growth. |
| CatBoost Plain and Ordered | 120 trees, depth two, learning rate 0.05, leaf L2 penalty 5. Both use the same seed, prior initialization, and deterministic split settings, with no bootstrap sampling. The boosting scheme changes between runs. |

The shared tree count and learning rate make this a bounded comparison, with each library using its own fitting procedure. The primary ranking measure is mean outer AP. Report the observed churn capture and false alarms at the three earlier training-recall scenarios. Compare equal-size lists within each fold as a check on ranking at specific points. Both diagnostics use the same existing validation folds.

## Ranking and threshold results

Average precision (AP) summarizes the precision observed while moving down the ranked scores and capturing more churn cases. The fold mean weights the five folds equally. At each training recall target, the inner folds set the model's cutoff. The table reports what happened on the outer folds at that cutoff. A false alarm is a flagged record with no observed churn in the outcome window.

| Model | Mean AP | 42% target, caught / false alarms | 62% target, caught / false alarms | 82% target, caught / false alarms |
| --- | ---: | ---: | ---: | ---: |
| Linear logistic | 0.440 | 19 / 25 | 32 / 239 | 40 / 426 |
| Piecewise logistic | 0.451 | 20 / 37 | 33 / 204 | 41 / 344 |
| XGBoost | 0.478 | 24 / 29 | 30 / 116 | 43 / 257 |
| RBF SVM | 0.487 | 22 / 16 | 28 / 157 | 42 / 624 |
| **LightGBM** | **0.581** | **23 / 15** | **34 / 97** | **45 / 285** |
| CatBoost Plain | 0.410 | 25 / 102 | 42 / 357 | 45 / 515 |
| CatBoost Ordered | 0.378 | 30 / 270 | 45 / 557 | 48 / 779 |

LightGBM had the highest AP in each fold. In fold 4, which contained seven churn cases, its AP was still 0.357. At the middle training recall scenario it captured four more cases than XGBoost with 19 fewer false alarms. At the broadest scenario it captured two more cases with 28 additional false alarms. Choosing a score cutoff changes the balance between those outcomes, even for the same ranking.

With the two fixed CatBoost configurations, Ordered scored below Plain on AP in all five folds. Its broader lists account for much of its additional capture at each cutoff. This comparison tests the ordered scheme on five numerical inputs. Across libraries, split growth and regularization both vary, so the results measure the complete configurations.

The policy that selected the highest inner AP chose LightGBM in four folds and RBF SVM in one. That policy reached 0.554 mean outer AP. The fixed LightGBM result is the strongest observed configuration on development. These folds reuse the same 50 churn cases that informed earlier analyses, and the training sets overlap across folds. The historical holdout received no predictions in this trial.

The follow-up comparison uses these fixed configurations as benchmarks for a pretrained tabular model. [TabPFN-2 comparison](no-complaint-tabpfn.md)

## Capture at equal list sizes

For each outer fold, use the number of records selected by piecewise logistic regression at its training-derived cutoff. Rank the same outer records for each model and take that many. The totals sum across folds and serve as comparison points. Each model could score the whole cohort.

| Model | 57 records selected | 237 selected | 385 selected |
| --- | ---: | ---: | ---: |
| Linear logistic | 20 | 30 | 40 |
| Piecewise logistic | 20 | 33 | 41 |
| XGBoost | 22 | 38 | 45 |
| RBF SVM | 24 | 30 | 36 |
| **LightGBM** | **26** | **41** | **46** |
| CatBoost Plain | 19 | 33 | 37 |
| CatBoost Ordered | 16 | 27 | 31 |

At 237 selections, LightGBM and XGBoost captured 37 of the same churn cases. LightGBM alone found another four, while XGBoost alone found one. Both missed eight. LightGBM gained one case in each of folds 2, 3, and 5 and tied on the count in folds 1 and 4. At 385 selections the difference narrowed to one case.

### Sensitivity to matching inputs across folds

The original split keeps identical full input profiles together. Distinct full profiles can still match on the five model inputs. Ten such groups crossed folds, covering 21 records and four churn cases. Removing those records from both sides of the nested comparison left 1,644 records and 46 cases. LightGBM still led on AP (0.568 versus 0.468 for XGBoost). At the middle equal-list point, it captured 37 of 46 cases versus 35 for XGBoost within 221 selections. This check uses a subset of the same development cohort.

## Reproduce

Use the [project data and environment setup](../README.md#reproduce). Install the three comparison libraries in the project environment:

```bash
.venv/bin/python -m pip install 'xgboost==3.4.1' 'lightgbm==4.7.0' 'catboost==1.2.10'
.venv/bin/python analysis/evaluate_no_complaint_boosting.py
.venv/bin/python analysis/evaluate_no_complaint_boosting.py --exclude-cross-fold-input-matches
```

On macOS, XGBoost and LightGBM can require a discoverable OpenMP runtime. In the verified arm64 environment, the scikit-learn wheel provides `libomp.dylib`. If an import fails because this library cannot be found, run the following commands in the same shell and retry. For other installations, use the libraries' platform setup instructions. [XGBoost installation](https://xgboost.readthedocs.io/en/stable/install.html) · [LightGBM installation](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html)

```bash
openmp_dir=$(.venv/bin/python -c 'from pathlib import Path; import sklearn; print(Path(sklearn.__file__).parent / ".dylibs")')
export DYLD_LIBRARY_PATH="$openmp_dir${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
```
