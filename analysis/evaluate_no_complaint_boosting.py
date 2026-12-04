"""Compare alternative boosting mechanisms with frozen churn benchmarks."""

from argparse import ArgumentParser
from math import ceil

import pandas as pd
from lightgbm import LGBMClassifier

from evaluate_complaint_signal import COMPLAINT_FIELD
from evaluate_no_complaint_model_families import (
    BOOSTING, RAW_INPUTS, SVM, build_rbf_svm, build_xgboost, print_family_comparison,
)
from evaluate_no_complaint_protocol import (
    CANDIDATES, SELECTED, evaluate_protocol, score_logistic_candidates,
)
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


LIGHTGBM = "LightGBM"
CATBOOST_PLAIN = "CatBoost Plain"
CATBOOST_ORDERED = "CatBoost Ordered"
METHODS = (*CANDIDATES, BOOSTING, SVM, LIGHTGBM, CATBOOST_PLAIN, CATBOOST_ORDERED, SELECTED)


def build_lightgbm(training_size):
    return LGBMClassifier(
        boosting_type="gbdt", n_estimators=120, learning_rate=0.05, num_leaves=4, max_depth=3,
        min_child_samples=ceil(0.04 * training_size), reg_lambda=5, deterministic=True,
        force_col_wise=True, random_state=42, n_jobs=1, verbosity=-1,
    )


def build_catboost(boosting_type):
    from catboost import CatBoostClassifier

    # A single changed setting isolates the effect of the boosting scheme.
    return CatBoostClassifier(
        boosting_type=boosting_type, iterations=120, depth=2, learning_rate=0.05,
        l2_leaf_reg=5, bootstrap_type="No", random_strength=0, boost_from_average=True,
        loss_function="Logloss", random_seed=42, thread_count=1, verbose=False, allow_writing_files=False,
    )


def score_boosting_candidates(training, validation):
    """Keep the inputs, validation rows, and existing comparator settings fixed."""
    scores = score_logistic_candidates(training, validation)
    train_inputs, validation_inputs = training[RAW_INPUTS], validation[RAW_INPUTS]
    labels = training["Churn"]
    models = {
        BOOSTING: build_xgboost(),
        LIGHTGBM: build_lightgbm(len(training)),
        CATBOOST_PLAIN: build_catboost("Plain"),
        CATBOOST_ORDERED: build_catboost("Ordered"),
    }
    candidates = {
        method: model.fit(train_inputs, labels).predict_proba(validation_inputs)[:, 1]
        for method, model in models.items()
    }
    svm = build_rbf_svm().fit(train_inputs, labels)
    candidates[SVM] = svm.decision_function(validation_inputs)
    return scores.assign(**candidates).loc[:, list(METHODS[:-1])]


def exclude_cross_fold_input_matches(segment, fold_by_record, *, input_columns=RAW_INPUTS):
    """Drop model input profiles that occur in more than one validation fold."""
    input_profiles = segment.groupby(input_columns, sort=False).ngroup()
    cross_fold = fold_by_record.loc[segment.index].groupby(input_profiles).transform("nunique").gt(1)
    return segment.loc[~cross_fold]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exclude-cross-fold-input-matches", action="store_true",
        help="Repeat the comparison after dropping five-input profiles shared across folds.",
    )
    args = parser.parse_args()

    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    segment = prepared.loc[prepared[COMPLAINT_FIELD].eq(0)]
    if args.exclude_cross_fold_input_matches:
        segment = exclude_cross_fold_input_matches(segment, fold_by_record)

    print(f"Development cohort: {len(segment):,} records, {segment['Churn'].sum()} churn cases")
    decisions, results = evaluate_protocol(
        segment, fold_by_record.loc[segment.index], score_candidates=score_boosting_candidates
    )

    print_family_comparison(decisions, results, METHODS)
    central = results.loc[results["training_recall_target"].eq(0.62)]
    matched_counts = central.pivot(index="fold", columns="method", values="churn_caught_at_reference_size")
    print("\nCases caught by fold at the 62% scenario's equal list sizes")
    print(matched_counts.loc[:, list(METHODS)].to_string())


if __name__ == "__main__":
    main()
