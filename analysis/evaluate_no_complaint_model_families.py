"""Compare regularized model families under the same training-only validation protocol."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from evaluate_complaint_signal import COMPLAINT_FIELD
from evaluate_no_complaint_protocol import (
    CANDIDATES, LINEAR, SELECTED, evaluate_protocol, score_logistic_candidates, summarize_results,
)
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


RAW_INPUTS = CANDIDATES[LINEAR]
FOREST = "Random Forest"
BOOSTING = "XGBoost"
SVM = "RBF SVM"
METHODS = (*CANDIDATES, FOREST, BOOSTING, SVM, SELECTED)


def build_random_forest():
    return RandomForestClassifier(
        n_estimators=200, max_depth=4, min_samples_leaf=0.025, max_features="sqrt", random_state=42, n_jobs=1,
    )


def build_xgboost():
    return XGBClassifier(
        n_estimators=120, max_depth=2, learning_rate=0.05, min_child_weight=2, reg_lambda=5,
        tree_method="hist", objective="binary:logistic", eval_metric="logloss", random_state=42, n_jobs=1,
    )


def build_rbf_svm():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))


def score_model_families(training, validation):
    """Fit one prechosen configuration per candidate and score the held-aside rows."""
    scores = score_logistic_candidates(training, validation)
    train_inputs, validation_inputs = training[RAW_INPUTS], validation[RAW_INPUTS]
    outcomes = training["Churn"]

    forest = build_random_forest().fit(train_inputs, outcomes)
    boosting = build_xgboost().fit(train_inputs, outcomes)
    svm = build_rbf_svm().fit(train_inputs, outcomes)
    return scores.assign(**{
        FOREST: forest.predict_proba(validation_inputs)[:, 1],
        BOOSTING: boosting.predict_proba(validation_inputs)[:, 1],
        SVM: svm.decision_function(validation_inputs),
    })


def print_family_comparison(decisions, results, methods):
    ranking = decisions[[f"outer {method}" for method in methods]].copy()
    ranking.columns = list(methods)
    print("Outer validation AP by fold")
    print(ranking.T.assign(mean_ap=ranking.mean()).to_string(float_format="{:.3f}".format))
    print("\nModel selected by inner validation in each outer fold")
    print(decisions["chosen"].to_string())

    print("\nOuter outcomes at thresholds chosen inside training")
    percent = "{:.1%}".format
    print(summarize_results(results).to_string(formatters={"observed_recall": percent, "precision": percent}))

    list_comparison = results.groupby(["method", "training_recall_target"])[
        ["reference_list_size", "churn_caught_at_reference_size"]
    ].sum()
    print("\nEqual-list comparison using the piecewise model's list size in each fold")
    print(list_comparison["churn_caught_at_reference_size"].unstack().loc[list(methods)].to_string())
    print("Records selected at each scenario:", list_comparison.loc[methods[0], "reference_list_size"].tolist())

    print("\nFold-level outcomes at the 62% training recall scenario")
    central = results.loc[results["training_recall_target"].eq(0.62)]
    print(central[["fold", "method", "churn_caught", "false_alarms"]].to_string(index=False))


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    segment = prepared.loc[prepared[COMPLAINT_FIELD].eq(0)]
    decisions, results = evaluate_protocol(
        segment, fold_by_record.loc[segment.index], score_candidates=score_model_families
    )
    print_family_comparison(decisions, results, METHODS)


if __name__ == "__main__":
    main()
