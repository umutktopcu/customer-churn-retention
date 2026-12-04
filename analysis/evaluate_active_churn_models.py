"""Compare churn models across all prepared active development records."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from evaluate_baselines import shuffle_for_ties
from evaluate_complaint_signal import COMPLAINT_FIELD, RECALL_TARGETS
from evaluate_logistic_models import CORE_FEATURES, score_churn_risk
from evaluate_no_complaint_boosting import LIGHTGBM, build_lightgbm, exclude_cross_fold_input_matches
from evaluate_no_complaint_model_families import (
    BOOSTING, FOREST, RAW_INPUTS, build_random_forest, build_xgboost,
)
from evaluate_no_complaint_protocol import choose_on_training
from evaluate_no_complaint_tabpfn import TABPFN, build_tabpfn, verified_checkpoint
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


HISTORICAL = "Logistic (four inputs)"
LOGISTIC = "Logistic (six inputs)"
LOGISTIC_REGRESSION = "Logistic regression"
INPUTS = [*RAW_INPUTS, COMPLAINT_FIELD]
METHODS = (HISTORICAL, LOGISTIC, FOREST, BOOSTING, LIGHTGBM, TABPFN)
CENTER_TARGET = 0.80


def score_models(training, validation, *, input_columns, checkpoint):
    training_inputs = training[input_columns]
    validation_inputs = validation[input_columns]
    labels = training["Churn"]
    scores = {LOGISTIC_REGRESSION: score_churn_risk(training, validation_inputs, input_columns)}
    models = {
        FOREST: build_random_forest(),
        BOOSTING: build_xgboost(),
        LIGHTGBM: build_lightgbm(len(training)),
        TABPFN: build_tabpfn(checkpoint),
    }
    for method, model in models.items():
        fitted = model.fit(training_inputs, labels)
        scores[method] = fitted.predict_proba(validation_inputs)[:, 1]
    return pd.DataFrame(scores, index=validation.index)


def score_active_candidates(training, validation, *, checkpoint):
    scores = score_models(training, validation, input_columns=INPUTS, checkpoint=checkpoint)
    scores.insert(0, HISTORICAL, score_churn_risk(training, validation, CORE_FEATURES))
    return scores.rename(columns={LOGISTIC_REGRESSION: LOGISTIC})


def predict_active_folds(prepared, membership, *, score_candidates):
    predictions, cutoffs = [], []
    for fold, validation in prepared.groupby(membership):
        training = prepared.loc[membership.ne(fold)]
        _, _, fold_cutoffs = choose_on_training(
            training, membership, score_candidates=score_candidates, recall_targets=RECALL_TARGETS,
        )
        validation = shuffle_for_ties(validation, int(fold))
        scores = score_candidates(training, validation[INPUTS])
        predictions.append(validation[["Churn", COMPLAINT_FIELD]].join(scores).assign(fold=fold))
        cutoffs.append(fold_cutoffs.assign(fold=fold))
    return pd.concat(predictions), pd.concat(cutoffs, ignore_index=True)


def ranking_by_segment(predictions):
    rows = []
    for fold, validation in predictions.groupby("fold"):
        complaint = validation[COMPLAINT_FIELD].eq(1)
        cohorts = {
            "All active": validation,
            "No complaint": validation.loc[~complaint],
            "Complaint": validation.loc[complaint],
        }
        for cohort, records in cohorts.items():
            for method in METHODS:
                rows.append({
                    "fold": fold, "cohort": cohort, "method": method,
                    "ap": average_precision_score(records["Churn"], records[method]),
                })
    return pd.DataFrame(rows)


def compare_active_lists(predictions, cutoffs):
    counts, center_lists = [], []
    for fold, validation in predictions.groupby("fold"):
        scores = validation[list(METHODS)]
        churn = validation["Churn"].eq(1)
        complaint = validation[COMPLAINT_FIELD].eq(1)
        ranks = scores.rank(ascending=False, method="first")
        for target, fold_cutoffs in cutoffs.loc[cutoffs.fold.eq(fold)].groupby("recall_target"):
            thresholds = fold_cutoffs.set_index("method")["score_cutoff"]
            threshold_list = scores.ge(thresholds, axis="columns")
            common_size = int(threshold_list[LOGISTIC].sum())
            matched_list = ranks.le(common_size)
            if target == CENTER_TARGET:
                center_lists.append(matched_list)

            for method in METHODS:
                flagged = threshold_list[method]
                caught = matched_list[method] & churn
                counts.append({
                    "fold": fold, "training_recall_target": target, "method": method,
                    "matched_size": common_size, "matched_churn": int(caught.sum()),
                    "matched_no_complaint": int((caught & ~complaint).sum()),
                    "matched_complaint": int((caught & complaint).sum()),
                    "threshold_churn": int((flagged & churn).sum()),
                    "threshold_false_alarms": int((flagged & ~churn).sum()),
                })
    return pd.DataFrame(counts), pd.concat(center_lists)


def compare_churn_hits(predictions, center_lists):
    cases = predictions.loc[predictions["Churn"].eq(1), COMPLAINT_FIELD]
    hits = center_lists.loc[cases.index]
    tabpfn = hits[TABPFN]
    rows = []
    for level, cohort in cases.groupby(cases):
        for method in (LOGISTIC, FOREST, BOOSTING, LIGHTGBM):
            comparator = hits[method].loc[cohort.index]
            candidate = tabpfn.loc[cohort.index]
            rows.append({
                "complaint": int(level), "comparator": method,
                "both": int((candidate & comparator).sum()),
                "TabPFN only": int((candidate & ~comparator).sum()),
                "comparator only": int((~candidate & comparator).sum()),
                "neither": int((~candidate & ~comparator).sum()),
            })
    return pd.DataFrame(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to tabpfn-v2-classifier-v2_default.ckpt")
    parser.add_argument(
        "--exclude-cross-fold-input-matches", action="store_true",
        help="Repeat the comparison after dropping six-input profiles shared across folds.",
    )
    args = parser.parse_args()
    try:
        checkpoint = verified_checkpoint(args.checkpoint)
    except ValueError as error:
        parser.error(str(error))

    torch.set_num_threads(4)
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    if args.exclude_cross_fold_input_matches:
        prepared = exclude_cross_fold_input_matches(prepared, fold_by_record, input_columns=INPUTS)
    print("Prepared development by complaint status")
    print(prepared.groupby(COMPLAINT_FIELD)["Churn"].agg(records="size", churn="sum").to_string(), flush=True)
    predictions, cutoffs = predict_active_folds(
        prepared, fold_by_record.loc[prepared.index],
        score_candidates=partial(score_active_candidates, checkpoint=checkpoint),
    )
    ranking = ranking_by_segment(predictions)
    mean_ap = ranking.groupby(["method", "cohort"])["ap"].mean().unstack("cohort")
    print("\nMean outer AP by cohort")
    print(mean_ap.loc[list(METHODS)].to_string(float_format="{:.3f}".format))
    print("\nAll-active AP by fold")
    print(ranking.loc[ranking.cohort.eq("All active")].pivot(index="method", columns="fold", values="ap")
          .loc[list(METHODS)].to_string(float_format="{:.3f}".format))

    results, center_lists = compare_active_lists(predictions, cutoffs)
    summary = results.groupby(["training_recall_target", "method"], sort=False)[
        ["matched_size", "matched_churn", "matched_complaint", "matched_no_complaint",
         "threshold_churn", "threshold_false_alarms"]
    ].sum()
    print("\nEqual-list capture and outcomes at training-derived thresholds")
    print(summary.to_string())
    print("\nPaired churn capture at the 80% scenario's equal list sizes")
    print(compare_churn_hits(predictions, center_lists).to_string(index=False))


if __name__ == "__main__":
    main()
