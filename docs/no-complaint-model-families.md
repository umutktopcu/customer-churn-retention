# Comparing Model Families for Churn Without a Complaint

XGBoost caught **43 of 50** observed churn cases with **257 false alarms** at the 82% training recall scenario. Piecewise logistic regression caught **41** cases with **344 false alarms**. RBF SVM gave the highest average precision and performed best in the shortest equal-list comparison. These are comparisons within the prepared development cohort.

## Why these candidates

The single-tree benchmark used a maximum depth of three and at least 5% of training records per leaf. Every fold chose subscription length for the first split. Across folds, 18 of 94 records in the shorter-tenure branch churned. The four or five leaves per fold assigned the same score to many records, and mean AP was 0.130. At a pooled comparison of 31 caught cases, the tree had 266 false alarms and piecewise logistic regression had 188. With 219 selections matched within folds, the tree caught 27 cases and piecewise logistic regression caught 31. Random selection within the tree's ties would have caught an estimated 25.4 cases. These results motivated evaluating whether ensembles of trees could improve the ranking.

The comparison tests two ways of combining trees and one model that uses similarity between scaled numerical records. The two existing logistic models provide baselines.

| Candidate | Question it tests here | Fixed configuration |
| --- | --- | --- |
| Linear and piecewise logistic regression | How far can a simple risk score and a bounded nonlinear effect take us? | Existing L2 penalty and five source fields, with training-derived call-frequency terms in the piecewise version |
| Random Forest | Can averaging trees trained on different samples improve the single tree's coarse ranking? | 200 trees, depth at most four, at least 2.5% of training records per leaf, square-root feature sampling |
| XGBoost | Can sequential, regularized updates learn interactions that improve false alarms and churn capture? | 120 depth-two trees, learning rate 0.05, minimum child weight 2, leaf-weight L2 penalty 5, histogram training |
| RBF SVM | Can a similarity-based boundary improve ranking with five numerical source fields and a small training set? | Training-only standardization, `C=1`, `gamma=scale`, decision score for ranking |

The forest and boosted trees have depth limits and restrictions on small splits. One configuration per candidate keeps the comparison manageable with 50 churn cases and limits repeated searches over the same data. The SVM decision score is a margin, and each model has its own risk threshold. [Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) · [XGBoost parameters](https://xgboost.readthedocs.io/en/stable/parameter.html) · [Support vector machines](https://scikit-learn.org/stable/modules/svm.html)

XGBoost represents gradient boosting in this trial. The source has a binary outcome at the end of month 12 and aggregated inputs. A survival study would need individual event or censoring times, a graph study would need customer relationships, and a sequential model would need event histories. [Source and field definitions](data-audit.md)

## Validation on aligned records

All five candidates use the same records, the same five raw fields, and the [training-only validation protocol](no-complaint-validation-protocol.md). Inner scores determine the threshold for each candidate. The outer fold measures outcomes at that frozen threshold. The same 1,665 records and 50 churn cases contribute one outer prediction per candidate. Mean AP summarizes the full ranking across the five outer folds.

| Model | Mean AP | 42% target, caught / false alarms | 62% target, caught / false alarms | 82% target, caught / false alarms |
| --- | ---: | ---: | ---: | ---: |
| Linear logistic | 0.440 | 19 / 25 | 32 / 239 | 40 / 426 |
| Piecewise logistic | 0.451 | 20 / 37 | 33 / 204 | 41 / 344 |
| Random Forest | 0.421 | 19 / 56 | 34 / 163 | 43 / 330 |
| XGBoost | 0.478 | 24 / 29 | 30 / 116 | 43 / 257 |
| RBF SVM | 0.487 | 22 / 16 | 28 / 157 | 42 / 624 |

The headings show the recall targets used to set each threshold in training. The recorded numbers show the resulting counts on the outer folds. At 62%, Random Forest caught one more churn case with 41 fewer false alarms than piecewise logistic regression. XGBoost had fewer false alarms and caught three fewer cases there. At 82%, XGBoost caught two more churn cases with 87 fewer false alarms. RBF SVM's highest mean AP and its false alarms at the broad threshold illustrate the difference between rank quality and cutoff performance.

The policy that chose the highest inner AP selected RBF SVM in four folds and XGBoost in one. Its mean outer AP was 0.476. At the 62% training scenario it caught 27 cases with 138 false alarms. Training-time selection and fixed-candidate results answer different evaluation questions.

## Compare the same number of selections

For each outer fold and scenario, use the list size produced by piecewise logistic regression at its training-derived cutoff. Every candidate ranks the same validation records and receives that list size. Ties follow the seeded fold order. This checks ranking while holding the number of flags equal within folds.

| Model | 57 records selected | 237 selected | 385 selected |
| --- | ---: | ---: | ---: |
| Linear logistic | 20 | 30 | 40 |
| Piecewise logistic | 20 | 33 | 41 |
| Random Forest | 17 | 35 | 44 |
| XGBoost | 22 | 38 | 45 |
| RBF SVM | 24 | 30 | 36 |

XGBoost is the strongest follow-up candidate for broader outreach in these comparisons. It caught five more cases at 237 selections and four more at 385 than the piecewise baseline. RBF SVM is a candidate for short lists. The target choice should guide which candidate is taken forward. These validation folds reuse the development cohort that informed earlier hypotheses. Treat this comparison as internal evidence and set the final candidate and operating rule before examining test outcomes.

The follow-up adds LightGBM and two CatBoost configurations with the same data and validation protocol. [Boosting comparison](no-complaint-boosting.md)

## Reproduce

Use the [data and environment setup](../README.md#reproduce) and install the additional dependency in the project environment:

```bash
.venv/bin/python analysis/evaluate_no_complaint_tree.py
.venv/bin/python -m pip install 'xgboost==3.4.1'
.venv/bin/python analysis/evaluate_no_complaint_model_families.py
```

XGBoost on macOS may need a discoverable OpenMP library. This run used the OpenMP runtime bundled with the installed scikit-learn wheel via a process-local `DYLD_LIBRARY_PATH`. The [XGBoost installation guide](https://xgboost.readthedocs.io/en/stable/install.html) also documents platform setup.
